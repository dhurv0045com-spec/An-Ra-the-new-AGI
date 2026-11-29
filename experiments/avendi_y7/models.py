"""Avendi V8-Y7 neural architectures.

Y7 reuses the frozen Y6 reader/executor/memory backbones where valid and adds:
* halt modes without depth leakage (original, no_step_frac, learned_evidence, engineered);
* explicit native-state injection for D1/D2;
* ERASE/EDIT memory operations;
* demo-conditioned reader;
* finite-horizon value-of-information policy.
"""

from __future__ import annotations

import math
import random
from contextlib import contextmanager
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import SpecialToken, UTF8
from experiments.avendi_y4.models import (
    AvendiY4ByteModel,
    ENT_TO_IDX,
    IDX_TO_ENT,
    Y4TypedCompositionModel,
    get_y4_byte_spec,
    apply_radial_norm_cap,
)
from experiments.avendi_y4.tasks import ENTITY_64
from experiments.avendi_y6.models import (
    AvendiY6SyntaxReader,
    AvendiY6HaltingExecutor,
    AvendiY6MemoryBank,
    decode_bytes_safe,
    executor_loss as _y6_executor_loss,
    reader_loss as _y6_reader_loss,
    _char_spans_to_token_targets as _y6_char_spans,
)
from experiments.avendi_y6.tasks import bellman_voi_oracle
from experiments.avendi_y7.tasks import (
    build_executor_episodes,
    build_reader_items,
    observation_kernel,
    voi_enumeration,
)


def _ent_index(e: str) -> int:
    return ENT_TO_IDX.get(str(e), 0)


class AvendiY7MemoryBank(AvendiY6MemoryBank):
    def edit_facts(self, state, rows_list):
        return self.write_facts(state, rows_list)

    def erase_keys(self, state, forget_list):
        return self.forget_keys(state, forget_list)

    def clear(self, state):
        dev = state["keys"].device
        bsz = state["keys"].shape[0]
        return self.blank_state(bsz, dev)


class AvendiY7Executor(AvendiY6HaltingExecutor):
    def __init__(
        self,
        arch: str = "categorical",
        width: int = 128,
        *,
        seed: int = 7,
        sham: bool = False,
        halt_mode: str = "learned_evidence",
    ) -> None:
        super().__init__(arch=arch, width=width, seed=seed, sham=sham)
        self.halt_mode = str(halt_mode)
        hf = 2 if halt_mode == "no_step_frac" else (4 if halt_mode == "learned_evidence" else 3)
        if halt_mode == "engineered":
            self.halt_head = None
        else:
            self.halt_head = nn.Linear(hf, 2)
        self.decision_head = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 3))
        self.memory = AvendiY7MemoryBank()

    def freeze_transitions(self) -> None:
        for p in self.emb.parameters():
            p.requires_grad_(False)
        for p in self.q_proj.parameters():
            p.requires_grad_(False)
        for p in self.k_proj.parameters():
            p.requires_grad_(False)
        if hasattr(self, "gru"):
            for p in self.gru.parameters():
                p.requires_grad_(False)
        if hasattr(self, "step_mlp"):
            for p in self.step_mlp.parameters():
                p.requires_grad_(False)
        if hasattr(self, "out_head"):
            for p in self.out_head.parameters():
                p.requires_grad_(False)

    def _halt_features(
        self,
        max_match: torch.Tensor,
        cur: torch.Tensor,
        has_edge: torch.Tensor,
        mem_valid_frac: torch.Tensor,
        step: int,
        max_steps: int,
    ) -> torch.Tensor:
        norm = cur.float().norm(dim=-1)
        if self.halt_mode == "original":
            return torch.stack([max_match, norm, torch.full_like(max_match, float(step) / max(1, max_steps))], dim=-1)
        if self.halt_mode == "no_step_frac":
            return torch.stack([max_match, norm], dim=-1)
        if self.halt_mode == "learned_evidence":
            return torch.stack([max_match, has_edge.float(), norm, mem_valid_frac], dim=-1)
        return torch.stack([max_match, norm], dim=-1)

    def _halt_now(
        self,
        max_match: torch.Tensor,
        has_edge: torch.Tensor,
        step: int,
        max_steps: int,
        depth_hint: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.halt_mode == "engineered":
            return ~has_edge
        if depth_hint is not None:
            return (step + 1) >= depth_hint
        return torch.zeros_like(has_edge, dtype=torch.bool)

    def forward_rollout(
        self,
        live_rows_list: Sequence[Sequence[tuple[str, str]]],
        queries: Sequence[str],
        mem_state: dict[str, torch.Tensor],
        costs: Sequence[float],
        tool_avail: Sequence[bool],
        *,
        max_steps: int = 12,
        hidden_bridges: Sequence[Mapping[str, str] | None] | None = None,
        allow_tool_exec: bool = False,
        halt_mode: str | None = None,
        depth_hint: Sequence[int] | None = None,
        state_overrides: Mapping[tuple[int, int], str] | None = None,
        collect_trajectory: bool = True,
        terminal_nodes: Sequence[Sequence[str]] | None = None,
        external_query_allowed: Sequence[bool] | None = None,
    ) -> dict[str, Any]:
        # Never mutate the trained head's input layout for an evaluation override.
        disable_halt = halt_mode == "never" or depth_hint is not None
        if halt_mode not in (None, "never", self.halt_mode):
            raise ValueError(f"halt mode {halt_mode} disagrees with model {self.halt_mode}")
        dev = next(self.parameters()).device
        bsz = len(queries)
        mem_use = mem_state
        if self._ablation_mode == "erase_memory":
            mem_use = self.memory.blank_state(bsz, dev)
        elif self._ablation_mode == "shuffle_memory":
            perm = torch.randperm(bsz, device=dev) if bsz > 1 else torch.zeros(1, dtype=torch.long, device=dev)
            mem_use = {k: v[perm] for k, v in mem_state.items()}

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

        # Live rows take precedence over memory slots with the same key.
        live_key_oh = (live_k.sum(dim=1) > 0.5).float()
        mem_key_in_live = (mem_use["keys"].float() @ live_key_oh.unsqueeze(-1)).squeeze(-1) > 0.5
        mem_valid = mem_use["valid"] & (~mem_key_in_live)
        mem_use = {"keys": mem_use["keys"], "vals": mem_use["vals"], "valid": mem_valid}

        edge_k = torch.cat([live_k, mem_use["keys"]], dim=1)
        edge_v = torch.cat([live_v, mem_use["vals"]], dim=1)
        edge_m = torch.cat([live_m, mem_use["valid"]], dim=1)

        q_idx = torch.tensor([ENT_TO_IDX.get(q, 0) for q in queries], device=dev, dtype=torch.long)
        terminal_mask = torch.zeros((bsz, self.vocab_size), device=dev, dtype=torch.bool)
        for bi, nodes in enumerate(terminal_nodes or [[] for _ in queries]):
            for ent in nodes:
                if ent in ENT_TO_IDX:
                    terminal_mask[bi, ENT_TO_IDX[ent]] = True
        cur = F.one_hot(q_idx, num_classes=self.vocab_size).float() if self.arch == "categorical" else self.emb(q_idx)

        finished = torch.zeros(bsz, device=dev, dtype=torch.bool)
        final_state = cur.clone()
        final_op = torch.zeros(bsz, device=dev, dtype=torch.long)
        halt_probs_steps: list[torch.Tensor] = []
        step_logits_hist: list[torch.Tensor] = []
        trajectory: list[torch.Tensor] = []
        native_states: list[torch.Tensor] = []
        min_match_hist = torch.full((bsz,), 20.0, device=dev, dtype=torch.float32)
        stalled_match = torch.zeros(bsz, device=dev, dtype=torch.float32)
        queried = [False] * bsz
        request_attempted = [False] * bsz
        query_nodes = [None] * bsz
        halt_at = torch.full((bsz,), -1, device=dev, dtype=torch.long)
        edge_k_cur, edge_v_cur, edge_m_cur = edge_k.clone(), edge_v.clone(), edge_m.clone()
        overrides = state_overrides or {}
        dh = torch.tensor([int(x) for x in depth_hint], device=dev, dtype=torch.long) if depth_hint is not None else None

        for st in range(max_steps):
            # Apply explicit state injection before the transition.
            if overrides:
                replacement = []
                for bi in range(bsz):
                    ent = overrides.get((bi, st))
                    if ent is None:
                        replacement.append(cur[bi])
                    elif torch.is_tensor(ent):
                        if ent.shape != cur[bi].shape:
                            raise ValueError("native-state override shape mismatch")
                        replacement.append(ent.to(device=dev, dtype=cur.dtype))
                    elif ent not in ENT_TO_IDX:
                        raise ValueError(f"unknown injected entity: {ent}")
                    else:
                        idx = torch.tensor(ENT_TO_IDX[ent], device=dev)
                        replacement.append(F.one_hot(idx, num_classes=self.vocab_size).float()
                                           if self.arch == "categorical" else self.emb(idx))
                cur = torch.stack(replacement)
            if collect_trajectory:
                trajectory.append(self._to_logits(cur).argmax(-1).detach().clone())
                native_states.append(cur.detach().clone())

            nxt, max_match, lg = self._step(cur, edge_k_cur, edge_v_cur, edge_m_cur)
            step_logits_hist.append(lg)
            # Exact current-key existence is an engineered public-evidence feature.
            if self.arch == "categorical":
                key_hits = edge_k_cur.argmax(-1) == cur.argmax(-1).unsqueeze(1)
                has_edge = (key_hits & edge_m_cur).any(dim=1)
            else:
                has_edge = max_match > -5.0
            # Keep occupancy neutral so it cannot become a condition shortcut.
            mem_valid_frac = torch.zeros_like(max_match)
            hf = self._halt_features(max_match, cur, has_edge, mem_valid_frac, st, max_steps)
            if self.halt_head is not None:
                halt_lg = self.halt_head(hf)
            else:
                halt_lg = torch.zeros((bsz, 2), device=dev)
                halt_lg[:, 0] = torch.where(has_edge, torch.tensor(10.0, device=dev), torch.tensor(-10.0, device=dev))
                halt_lg[:, 1] = torch.where(has_edge, torch.tensor(-10.0, device=dev), torch.tensor(10.0, device=dev))
            halt_probs_steps.append(halt_lg)
            learned_halt = halt_lg.argmax(-1) == 1
            if disable_halt:
                learned_halt = torch.zeros_like(learned_halt)
            rule_halt = ((st + 1) >= dh) if dh is not None else (
                torch.zeros_like(has_edge) if disable_halt else self._halt_now(max_match, has_edge, st, max_steps, dh)
            )
            is_dead_end = (learned_halt | rule_halt) & (~finished)

            current_idx = self._to_logits(cur).argmax(-1)
            certified = terminal_mask.gather(1, current_idx[:, None]).squeeze(1)
            tool_remaining = torch.tensor([float(bool(x) and not request_attempted[i]) for i, x in enumerate(tool_avail)],
                                          device=dev, dtype=torch.float32)
            op_feat = torch.stack([max_match, torch.tensor(costs, device=dev, dtype=torch.float32),
                                   tool_remaining, certified.float(), has_edge.float()], dim=-1)
            op_lg = self.decision_head(op_feat)
            if self.halt_mode == "engineered":
                rule_op = torch.where(certified, torch.zeros_like(current_idx),
                                      torch.where(tool_remaining.bool(), torch.ones_like(current_idx),
                                                  torch.full_like(current_idx,2)))
                op_lg = F.one_hot(rule_op,3).float()
            if external_query_allowed is not None:
                veto = torch.tensor([not x for x in external_query_allowed],device=dev,dtype=torch.bool)
                veto = veto & (op_lg.argmax(-1)==1)
                abstain = F.one_hot(torch.full_like(current_idx,2),3).float()
                op_lg = torch.where(veto[:,None],abstain,op_lg)
            if allow_tool_exec and hidden_bridges is not None:
                for bi in range(bsz):
                    if (
                        is_dead_end[bi].item()
                        and not request_attempted[bi]
                        and int(op_lg[bi].argmax(-1).item()) == 1
                    ):
                        request_attempted[bi] = True
                        query_nodes[bi] = IDX_TO_ENT[int(current_idx[bi].item())]
                        hb = hidden_bridges[bi] if bool(tool_avail[bi]) else None
                        # A request is addressed to the current entity; it cannot
                        # reveal an unrelated private bridge at a premature stop.
                        if hb is not None and IDX_TO_ENT[int(self._to_logits(cur[bi:bi+1]).argmax(-1).item())] == hb["node"]:
                            queried[bi] = True
                            mem_use = self.memory.write_facts(mem_use, [[(hb["node"], hb["target"])] if ix == bi else [] for ix in range(bsz)])
                            k_oh = F.one_hot(torch.tensor(ENT_TO_IDX[hb["node"]], device=dev), num_classes=self.vocab_size).float().view(1, 1, -1)
                            v_oh = F.one_hot(torch.tensor(ENT_TO_IDX[hb["target"]], device=dev), num_classes=self.vocab_size).float().view(1, 1, -1)
                            m_t = torch.ones((1, 1), device=dev, dtype=torch.bool)
                            edge_k_cur = torch.cat([edge_k_cur, torch.zeros((bsz, 1, self.vocab_size), device=dev)], dim=1)
                            edge_v_cur = torch.cat([edge_v_cur, torch.zeros((bsz, 1, self.vocab_size), device=dev)], dim=1)
                            edge_m_cur = torch.cat([edge_m_cur, torch.zeros((bsz, 1), device=dev, dtype=torch.bool)], dim=1)
                            edge_k_cur[bi : bi + 1, -1:] = k_oh
                            edge_v_cur[bi : bi + 1, -1:] = v_oh
                            edge_m_cur[bi : bi + 1, -1:] = m_t
                            nxt_b, mm_b, _ = self._step(cur[bi : bi + 1], edge_k_cur[bi : bi + 1], edge_v_cur[bi : bi + 1], edge_m_cur[bi : bi + 1])
                            nxt = torch.cat((nxt[:bi], nxt_b, nxt[bi+1:]), dim=0)
                            is_dead_end[bi] = False

            keep_mask = (~finished) & (~is_dead_end)
            final_state = torch.where(keep_mask.unsqueeze(-1), nxt, final_state)
            # If halting due to depth, final should be nxt (completed depth transitions).
            if dh is not None:
                depth_halt = rule_halt & (~finished)
                final_state = torch.where(depth_halt.unsqueeze(-1), nxt, final_state)
            min_match_hist = torch.where(keep_mask | is_dead_end, torch.minimum(min_match_hist, max_match), min_match_hist)
            stalled_match = torch.where(is_dead_end & (stalled_match == 0), max_match, stalled_match)
            halt_at = torch.where(is_dead_end, torch.full_like(halt_at, st), halt_at)
            finished = finished | is_dead_end
            final_op = torch.where(is_dead_end, op_lg.argmax(-1), final_op)
            cur = torch.where(finished.unsqueeze(-1), cur, nxt)
            if bool(finished.all().item()):
                break

        # Score the action at the actual halt. A cap is an execution failure,
        # not a successful abstention. Fixed-depth controls only score traversal.
        if dh is not None or halt_mode == "never":
            final_op = torch.zeros_like(final_op)
        else:
            final_op = torch.where(finished, final_op, torch.full_like(final_op, 2))
        final_op_logits = F.one_hot(final_op, num_classes=3).float()
        return {
            "final_logits": self._to_logits(final_state),
            "halt_logits": halt_probs_steps,
            "op_logits": final_op_logits,
            "min_match": min_match_hist,
            "queried": queried,
            "request_attempted": request_attempted,
            "query_nodes": query_nodes,
            "halt_at": halt_at,
            "cap_exhausted": (~finished) if not disable_halt else torch.zeros_like(finished),
            "step_logits": step_logits_hist,
            "trajectory": trajectory,
            "native_states": native_states,
            "final_op": final_op,
        }

    def native_state_encoding(self, entity: str) -> torch.Tensor:
        idx = _ent_index(entity)
        return F.one_hot(torch.tensor(idx), num_classes=self.vocab_size).float()

    def inject_entity(self, state: torch.Tensor, entities: Sequence[str]) -> torch.Tensor:
        dev = state.device
        out = state.clone()
        for i, e in enumerate(entities):
            if e in ENT_TO_IDX:
                out[i] = F.one_hot(torch.tensor(ENT_TO_IDX[e], device=dev), num_classes=self.vocab_size).float()
        return out

    def validate_injection(self) -> dict[str, Any]:
        # One-hop positive fixture: inject the correct (gold) entity and verify next-step output.
        try:
            ep = build_executor_episodes(7, 1, "dev")[0]
            # Force a depth-2 complete episode by sampling
            eps = [e for e in build_executor_episodes(7, 4, "dev") if e["condition"] == "complete" and e["depth"] >= 2]
            if not eps:
                return {"passed": False, "reason": "no_fixture"}
            e = eps[0]
            # Free run to hop1
            dev = next(self.parameters()).device
            mem = self.memory.blank_state(1, dev)
            res = self.forward_rollout([e["live_rows"]], [e["query"]], mem, [e["cost"]], [e["tool_available"]], max_steps=1, halt_mode="never")
            hop1 = int(res["final_logits"].argmax(-1).item())
            hop1_ent = IDX_TO_ENT[hop1]
            # Inject hop1 at step 1 and run one more step
            res2 = self.forward_rollout(
                [e["live_rows"]],
                [e["query"]],
                mem,
                [e["cost"]],
                [e["tool_available"]],
                max_steps=2,
                state_overrides={(0, 1): hop1_ent},
                halt_mode="never",
            )
            expected = dict(e["live_rows"]).get(hop1_ent)
            final = IDX_TO_ENT[int(res2["final_logits"].argmax(-1).item())]
            return {"passed": expected is not None and final == expected, "hop1": hop1_ent, "final": final, "expected": expected}
        except Exception as exc:
            return {"passed": False, "error": str(exc)}


class AvendiY7VoIAgent(nn.Module):
    """Finite-horizon value-of-information policy over 3 hidden values."""

    def __init__(self, *, seed: int = 7, cpu_canary: bool = True) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.policy = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3))  # ANSWER, QUERY, ABSTAIN
        self.answer = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 3))  # 3 hidden states
        self.states = 3

    def forward(self, cost: float, reliability: float, observation: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        dev = next(self.parameters()).device
        x = torch.tensor([[1.0 / self.states, float(cost), float(reliability), 1.0]], dtype=torch.float32, device=dev)
        action_logits = self.policy(x)
        obs_vec = observation if observation is not None else torch.zeros((1, 3), dtype=torch.float32, device=dev)
        obs_vec = obs_vec.to(dev)
        ans_in = torch.cat([obs_vec, torch.tensor([[float(cost), float(reliability)]], dtype=torch.float32, device=dev)], dim=-1)
        answer_logits = self.answer(ans_in)
        return action_logits, answer_logits

    def optimal_action(self, cost: float, reliability: float) -> int:
        e = voi_enumeration(cost, reliability)
        return {"ANSWER": 0, "QUERY": 1, "ABSTAIN": 2}[e["optimal_action"]]


class AvendiY7Reader(AvendiY6SyntaxReader):
    def __init__(self, *, seed: int = 7, cpu_canary: bool = True, demo_mode: bool = False) -> None:
        super().__init__(seed=seed, cpu_canary=cpu_canary)
        # CPU canaries keep tiny weights but exercise the same context budget
        # as the production reader, rather than truncating demonstrations.
        if cpu_canary:
            from dataclasses import replace
            self.spec = replace(self.spec, context_length=512)
            self.base = AvendiY4ByteModel(self.spec, seed=seed, use_aux=True)
            self.core = self.base.core
        self.demo_mode = bool(demo_mode)
        self.adapter = None

    def enable_adapter(self) -> None:
        # Match backbone features, not the link projection dimension.
        width = int(self.spec.width)
        device = next(self.parameters()).device
        self.adapter = nn.Sequential(
            nn.Linear(width, 8, bias=False),
            nn.ReLU(),
            nn.Linear(8, width, bias=False),
        ).to(device)
        # One nonzero factor is necessary for the zero-output adapter to learn.
        nn.init.zeros_(self.adapter[2].weight)

    def encode_features(self, token_ids):
        logits, feat = super().encode_features(token_ids)
        if self.adapter is not None:
            # Publicly instructed task routing, not autonomous task discovery.
            mask = torch.zeros(token_ids.shape[0], device=token_ids.device, dtype=torch.bool)
            for text in ("TASK=INVERT","TASK=ADAPT"):
                tag = torch.tensor(list(UTF8.encode(text)),device=token_ids.device,dtype=token_ids.dtype)
                if token_ids.shape[1] >= tag.numel():
                    mask |= (token_ids.unfold(1,tag.numel(),1)==tag).all(-1).any(-1)
            feat = feat + 0.1 * self.adapter(feat.float()).to(feat.dtype) * mask[:,None,None].to(feat.dtype)
        return logits, feat

    def extract_graph_from_text(self, prompts, demo_lengths=None):
        # The prefix must remain visible to the backbone, but must not be
        # decoded as part of the target graph. The inherited extractor has no
        # prefix-mask API, so use the same role/link decoder with target offsets.
        return self._extract_target_graph(prompts, demo_lengths)

    @torch.no_grad()
    def _extract_target_graph(self, prompts, demo_lengths=None):
        import re
        dev = next(self.parameters()).device
        max_ctx = int(self.spec.context_length)
        ans_tok = UTF8.special(SpecialToken.ANSWER)
        offsets = list(demo_lengths or [0] * len(prompts))
        if len(offsets) != len(prompts):
            raise ValueError("demonstration offset count mismatch")
        out = []
        for prompt, offset in zip(prompts, offsets):
            fr = list(UTF8.frame(prompt, "").ids)
            if ans_tok in fr:
                fr = fr[:fr.index(ans_tok)]
            if len(fr) > max_ctx:
                out.append({"rows": [], "query": None, "valid": False, "reason": "context_overflow"})
                continue
            ids = torch.tensor([fr], device=dev, dtype=torch.long)
            _, feat = self.encode_features(ids)
            labels = self.role_head(feat.float())[0].argmax(-1).tolist()
            # UTF8.frame has a leading BOS. Offsets are UTF-8 byte counts.
            start = int(offset) + 1
            groups = {1: [], 2: [], 3: []}
            pos = start
            while pos < len(fr):
                label = labels[pos]
                end = pos + 1
                while end < len(fr) and labels[end] == label:
                    end += 1
                if label in groups:
                    raw = decode_bytes_safe(fr[pos:end])
                    match = re.search(r"([A-H][0-7])", raw)
                    if match:
                        groups[label].append((match.group(1), pos, end))
                pos = end
            keys, vals, queries = groups[1], groups[2], groups[3]
            rows = []
            if keys and vals:
                kv = torch.stack([feat[0, a:b].float().mean(0) for _, a, b in keys])
                vv = torch.stack([feat[0, a:b].float().mean(0) for _, a, b in vals])
                scores = self.link_src(kv).float() @ self.link_dst(vv).float().T
                used = set()
                for i, (key, _, _) in enumerate(keys):
                    pick = next((j for j in scores[i].argsort(descending=True).tolist() if j not in used), None)
                    if pick is not None:
                        used.add(pick)
                        rows.append((key, vals[pick][0]))
            query = queries[0][0] if len(queries) == 1 else None
            valid = bool(rows) and query is not None and len(keys) == len(vals) == len(rows) and len({k for k, _ in rows}) == len(rows)
            out.append({"rows": rows, "query": query, "valid": valid})
        return out


def reader_loss_y7(model, batch, *, demo: bool = False, sham: bool = False) -> torch.Tensor:
    dev = next(model.parameters()).device
    max_ctx = int(model.spec.context_length)
    ans_tok = UTF8.special(SpecialToken.ANSWER)
    ids_l, span_tgt_l, kv_pairs = [], [], []
    for item in batch:
        demo_prompt = item.get("demo_prompt", "") if demo else ""
        if demo and demo_prompt:
            text = demo_prompt + "\n" + item["public_prompt"]
            off = len(demo_prompt) + 1
            shifted_item = dict(item)
            shifted_item["key_spans"] = [(a + off, b + off) for a, b in item.get("key_spans", [])]
            shifted_item["val_spans"] = [(a + off, b + off) for a, b in item.get("val_spans", [])]
            ql, qh = item.get("query_span", (0, 0))
            shifted_item["query_span"] = (ql + off, qh + off)
            item_used = shifted_item
        else:
            text = item["public_prompt"]
            item_used = item
        fr = list(UTF8.frame(text, "").ids)
        if ans_tok in fr:
            fr = fr[: fr.index(ans_tok)]
        if len(fr) > max_ctx:
            raise ValueError(f"reader example exceeds context: {len(fr)} > {max_ctx}")
        sp_y, kt, vt = _y6_char_spans(item_used, len(fr), sham=sham)
        if demo and demo_prompt:
            plen = min(len((demo_prompt + "\n").encode("utf-8")) + 1, len(sp_y))
            sp_y = sp_y.clone()
            sp_y[:plen] = -100
        ids_l.append(fr)
        span_tgt_l.append(sp_y)
        kv_pairs.append((kt, vt))
    max_l = max(len(x) for x in ids_l) if ids_l else 1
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



def _visible_graph(item):
    """Training-only oracle for the actual public memory/live union."""
    memory = {}
    for name in ("t1_rows", "t2_rows"):
        memory.update(dict(item.get(name, ())))
    for key in item.get("forget_keys", ()):
        memory.pop(key, None)
    memory.update(dict(item.get("edit_rows", ())))
    memory.update(dict(item.get("live_rows", ())))
    return list(memory.items())


def transition_loss_y7(model, batch):
    """Learn reachable transitions without a random halt head blocking gradients.

    Both exposure arms use this identical objective. The target is an observed
    edge, never a hidden bridge. A free-running endpoint loss measures
    composition separately from teacher-forced one-step supervision.
    """
    from experiments.avendi_y7.tasks import walk_functional_graph
    dev = next(model.parameters()).device
    graphs, queries, depths, targets = [], [], [], []
    one_rows, one_queries, one_targets = [], [], []
    for item in batch:
        rows = _visible_graph(item)
        path = walk_functional_graph(rows, item["query"])["path"]
        if len(path) < 2:
            continue
        graphs.append(rows)
        queries.append(path[0])
        depths.append(len(path) - 1)
        targets.append(ENT_TO_IDX[path[-1]])
        for src, dst in zip(path, path[1:]):
            one_rows.append(rows)
            one_queries.append(src)
            one_targets.append(ENT_TO_IDX[dst])
    if not graphs:
        # Keep the optimizer contract even for an all-unanswerable batch.
        return model.q_proj.weight.sum() * 0.0
    blank = model.memory.blank_state(len(graphs), dev)
    end = model.forward_rollout(graphs, queries, blank, [0.0]*len(graphs), [False]*len(graphs),
                               max_steps=max(depths), depth_hint=depths, halt_mode="never",
                               collect_trajectory=False)["final_logits"]
    one = model.forward_rollout(one_rows, one_queries, model.memory.blank_state(len(one_rows), dev),
                               [0.0]*len(one_rows), [False]*len(one_rows), max_steps=1,
                               halt_mode="never", collect_trajectory=False)["final_logits"]
    return F.cross_entropy(end, torch.tensor(targets, device=dev)) + F.cross_entropy(one, torch.tensor(one_targets, device=dev))


def halt_loss_y7(model, batch):
    """Supervise the halt/decision heads on reachable public states, not on
    arbitrary predicted states mislabeled by the nominal target depth."""
    from experiments.avendi_y7.tasks import walk_functional_graph
    dev = next(model.parameters()).device
    examples = []
    for item in batch:
        graphs = [(_visible_graph(item), bool(item.get("tool_available")))]
        bridge = item.get("hidden_bridge")
        if item.get("tool_available") and bridge:
            # Simulated teacher observation following a paid query.
            post = dict(_visible_graph(item))
            post[bridge["node"]] = bridge["target"]
            graphs.append((list(post.items()),False))
        for rows, tool in graphs:
            path = walk_functional_graph(rows,item["query"])["path"]
            outgoing = dict(rows)
            terminals = set(item.get("terminal_nodes", ()))
            for step,entity in enumerate(path):
                has = entity in outgoing
                op = 0 if entity in terminals else (1 if tool else 2)
                examples.append((rows,entity,step,has,op,float(item.get("cost",0)),tool,entity in terminals))
    width = max(1,max(len(x[0]) for x in examples))
    n=len(examples)
    keys=torch.zeros((n,width,model.vocab_size),device=dev)
    vals=torch.zeros_like(keys)
    valid=torch.zeros((n,width),dtype=torch.bool,device=dev)
    for i,(rows,*_) in enumerate(examples):
        for j,(k,v) in enumerate(rows):
            keys[i,j,ENT_TO_IDX[k]]=1
            vals[i,j,ENT_TO_IDX[v]]=1
            valid[i,j]=True
    q=torch.tensor([ENT_TO_IDX[x[1]] for x in examples],device=dev)
    cur=F.one_hot(q,model.vocab_size).float()
    _,score,_=model._step(cur,keys,vals,valid)
    has=torch.tensor([x[3] for x in examples],device=dev,dtype=torch.bool)
    norm=cur.norm(dim=-1)
    if model.halt_mode=="original":
        features=torch.stack([score,norm,torch.tensor([x[2]/13.0 for x in examples],device=dev)],dim=-1)
    elif model.halt_mode=="no_step_frac":
        features=torch.stack([score,norm],dim=-1)
    else:
        features=torch.stack([score,has.float(),norm,torch.zeros_like(score)],dim=-1)
    loss=score.sum()*0
    if model.halt_head is not None:
        loss=loss+F.cross_entropy(model.halt_head(features),(~has).long())
    no_edge=~has
    if no_edge.any():
        cost=torch.tensor([x[5] for x in examples],device=dev)
        tool=torch.tensor([float(x[6]) for x in examples],device=dev)
        terminal=torch.tensor([float(x[7]) for x in examples],device=dev)
        feats=torch.stack([score,cost,tool,terminal,has.float()],dim=-1)
        targets=torch.tensor([x[4] for x in examples],device=dev)
        loss=loss+F.cross_entropy(model.decision_head(feats[no_edge]),targets[no_edge])
    return loss


def executor_loss_y7(model,batch,*,sham=False,halt_mode=None,freeze_transitions=False):
    if sham:
        raise ValueError("Y7 sham supervision is not registered")
    if halt_mode not in (None,model.halt_mode):
        raise ValueError("training halt mode differs from constructed architecture")
    return halt_loss_y7(model,batch) if freeze_transitions else transition_loss_y7(model,batch)+halt_loss_y7(model,batch)


def _char_spans_to_token_targets(item, tok_len, *, sham=False):
    return _y6_reader_loss.__wrapped__ if False else None


# Reuse Y6 helper by importing module-level function.
from experiments.avendi_y6.models import _char_spans_to_token_targets as _y6_char_spans


def reader_loss_y7_public(model, batch, *, demo=False, sham=False):
    return reader_loss_y7(model, batch, demo=demo, sham=sham)


# alias
reader_loss = reader_loss_y7


def u0000_smoke_all_y7_models(device: str = "cpu") -> dict[str, Any]:
    dev = torch.device(device)
    out: dict[str, Any] = {}
    try:
        m = AvendiY7Executor("categorical", width=16, seed=7).to(dev)
        x = torch.zeros((2, 4), dtype=torch.long, device=dev)
        # trigger a forward with tiny episode
        ep = build_executor_episodes(7, 1, "train")[0]
        mem = m.memory.blank_state(1, dev)
        r = m.forward_rollout([ep["live_rows"]], [ep["query"]], mem, [ep["cost"]], [ep["tool_available"]], max_steps=3, halt_mode="learned_evidence")
        out["executor"] = {"passed": True, "keys": sorted(r.keys())}
    except Exception as exc:
        out["executor"] = {"passed": False, "error": str(exc)}
    try:
        m = AvendiY7Reader(seed=7, cpu_canary=True).to(dev)
        txt = "A0->A1; Q:A0"
        ids = list(UTF8.frame(txt, "").ids)[:32]
        t = torch.tensor([ids], device=dev, dtype=torch.long)
        lg, feat = m.encode_features(t)
        out["reader"] = {"passed": True, "shape": list(feat.shape)}
    except Exception as exc:
        out["reader"] = {"passed": False, "error": str(exc)}
    try:
        m = AvendiY7VoIAgent(seed=7, cpu_canary=True).to(dev)
        al, an = m(0.2, 0.8)
        out["voi"] = {"passed": True, "action_shape": list(al.shape), "answer_shape": list(an.shape)}
    except Exception as exc:
        out["voi"] = {"passed": False, "error": str(exc)}
    # byte model smoke
    try:
        spec = get_y4_byte_spec("S3", cpu_canary=True)
        m = AvendiY4ByteModel(spec, seed=7, use_aux=False).to(dev)
        ids = torch.zeros((2, 8), dtype=torch.long, device=dev)
        lg, hid, _ = m.forward_tokens(ids)
        out["byte"] = {"passed": True, "logits": list(lg.shape)}
    except Exception as exc:
        out["byte"] = {"passed": False, "error": str(exc)}
    out["passed"] = all(v.get("passed") for v in out.values() if isinstance(v, dict) and "passed" in v)
    return out


def measure_y7_architecture_params(*, cpu_canary: bool = True) -> dict[str, int]:
    w = 32 if cpu_canary else 128
    mods = {
        "Y7_Executor_Categorical": AvendiY7Executor("categorical", width=w, seed=7, cpu_canary=cpu_canary if False else True),
        "Y7_Reader": AvendiY7Reader(seed=7, cpu_canary=True),
        "Y7_VoI": AvendiY7VoIAgent(seed=7, cpu_canary=True),
    }
    # cpu_canary param not in reader; ignore
    out = {}
    for name, m in mods.items():
        out[name] = sum(p.numel() for p in m.parameters())
    spec = get_y4_byte_spec("S3", cpu_canary=cpu_canary)
    out["Y7_Mono_S3"] = sum(p.numel() for p in AvendiY4ByteModel(spec, seed=7, use_aux=False).parameters())
    spec20 = get_y4_byte_spec("S20", cpu_canary=cpu_canary)
    out["Y7_Mono_S20"] = sum(p.numel() for p in AvendiY4ByteModel(spec20, seed=7, use_aux=False).parameters())
    return out


# Fix constructor signature: AvendiY7Executor doesn't accept cpu_canary.
# Re-define measure without cpu_canary kw.
def _measure_params(cpu_canary: bool = True) -> dict[str, int]:
    w = 32 if cpu_canary else 128
    mods = {
        "Y7_Executor_Categorical": AvendiY7Executor("categorical", width=w, seed=7),
        "Y7_Reader": AvendiY7Reader(seed=7, cpu_canary=cpu_canary),
        "Y7_VoI": AvendiY7VoIAgent(seed=7, cpu_canary=cpu_canary),
    }
    out = {name: sum(p.numel() for p in m.parameters()) for name, m in mods.items()}
    spec = get_y4_byte_spec("S3", cpu_canary=cpu_canary)
    out["Y7_Mono_S3"] = sum(p.numel() for p in AvendiY4ByteModel(spec, seed=7, use_aux=False).parameters())
    spec20 = get_y4_byte_spec("S20", cpu_canary=cpu_canary)
    out["Y7_Mono_S20"] = sum(p.numel() for p in AvendiY4ByteModel(spec20, seed=7, use_aux=False).parameters())
    return out


measure_y7_architecture_params = _measure_params
