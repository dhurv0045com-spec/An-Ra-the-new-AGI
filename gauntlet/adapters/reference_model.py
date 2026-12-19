"""Branch-independent reference byte transformer, encoder, scorer, and objective helpers."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import math
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import SpecialToken, UTF8
from v5_model.core import packed_layout

REFERENCE_ARCHITECTURES: tuple[str, ...] = (
    "Base",
    "P-Ref+",
    "P-Ref+-Sham",
    "P-Ref+-DenseCtrl",
    "C-READ+",
    "C-READ+-Single",
    "C-READ+-Parallel",
    "C-READ+-Sequential",
    "C-REL+",
    "C-REL+-NoMessage",
    "C-REL+-DenseCtrl",
    "C-DEPTH+",
    "C-OP+",
    "C-OP+-DenseCtrl",
    "C-TRANSPORT+",
    "C-CE+",
    "C-CE+-Sham",
    "C-MEM+",
    "D-GRAFT+-Parent",
    "D-GRAFT+",
    "D-GRAFT+-Sham",
    "D-GRAFT+-DenseCtrl",
)

REFERENCE_ABLATIONS: tuple[str, ...] = (
    "disable_donor",
    "disable_pointer",
    "disable_relation",
    "disable_recurrence",
    "disable_memory",
    "disable_operator",
)


def encode_byte_prompt_and_target(
    prompt: str,
    target_text: str,
    *,
    max_length: int = 512,
) -> tuple[list[int], list[bool], int]:
    """Encode `(prompt, target)` using UTF8 byte tokens with fixed `prompt_end` index."""
    p_ids = [UTF8.bos_id, *UTF8.encode(str(prompt)), UTF8.special(SpecialToken.ANSWER)]
    t_ids = [*UTF8.encode(str(target_text)), UTF8.eos_id]
    keep_p = max(4, int(max_length) - len(t_ids))
    if len(p_ids) > keep_p:
        p_ids = p_ids[-keep_p:]
    prompt_end = len(p_ids) - 1
    ids = p_ids + t_ids
    eligible = [False] * len(p_ids) + [True] * len(t_ids)
    return ids[:max_length], eligible[:max_length], prompt_end


def batched_byte_candidate_scores(
    model: nn.Module,
    prompt: str,
    candidates: Sequence[str],
    *,
    max_length: int = 512,
    include_eos: bool | Sequence[bool] = True,
) -> torch.Tensor:
    """Batch candidate continuations into one causal forward pass."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    device = next(model.parameters()).device
    eos_flags = (
        [bool(include_eos)] * len(candidates)
        if isinstance(include_eos, bool)
        else [bool(x) for x in include_eos]
    )
    rows: list[tuple[list[int], list[bool], int]] = []
    for cand, eos in zip(candidates, eos_flags):
        ids, elig, end = encode_byte_prompt_and_target(prompt, str(cand), max_length=max_length)
        if not eos:
            ids, elig = ids[:-1], elig[:-1]
        rows.append((ids, elig, end))
    width = max(len(r[0]) for r in rows)
    toks = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    eligible = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for i, (ids, mask, _) in enumerate(rows):
        toks[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        eligible[i, : len(mask)] = torch.tensor(mask, dtype=torch.bool, device=device)
    positions, attention = packed_layout(torch.zeros_like(toks), torch_module=torch)
    ends = torch.tensor([r[2] for r in rows], dtype=torch.long, device=device)
    out = model(toks, positions, attention, prompt_end_positions=ends)
    logp = out["log_p_unified"] if "log_p_unified" in out else torch.log_softmax(out["logits"].float(), dim=-1)
    nll = F.nll_loss(
        logp[:, :-1].float().reshape(-1, logp.size(-1)),
        toks[:, 1:].reshape(-1),
        reduction="none",
    ).view(len(rows), -1)
    return -(nll * eligible[:, 1:].float()).sum(-1)


class _ReferenceCausalCore(nn.Module):
    """Minimal FP16-safe causal self-attention core exposing `forward_hidden`."""

    def __init__(self, vocab_size: int = 264, d_model: int = 32, max_ctx: int = 512) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_ctx, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln = nn.LayerNorm(d_model)
        self.d_model = d_model
        self.max_ctx = max_ctx

    def forward_hidden(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = token_ids.shape
        pos_idx = positions.clamp(0, self.max_ctx - 1)
        x = self.embedding(token_ids) + self.pos_emb(pos_idx)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        with torch.amp.autocast(token_ids.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(float(self.d_model))
            causal = torch.triu(torch.ones((seq_len, seq_len), device=token_ids.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(causal.unsqueeze(0), torch.finfo(torch.float32).min)
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v.float())
        return self.ln((x.float() + self.out_proj(ctx).float())).to(x.dtype)


class GauntletReferenceByteModel(nn.Module):
    """Self-contained reference causal byte model compatible with all Gauntlet white-box/black-box testers."""

    def __init__(
        self,
        architecture: str = "Base",
        *,
        seed: int = 7,
        d_model: int = 32,
        vocab_size: int = 264,
        max_ctx: int = 512,
    ) -> None:
        super().__init__()
        if architecture not in REFERENCE_ARCHITECTURES:
            raise ValueError(f"Unsupported architecture: {architecture!r}")
        torch.manual_seed(int(seed))
        self.x7_architecture = architecture
        self.architecture = architecture
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_ctx = max_ctx
        self.core = _ReferenceCausalCore(vocab_size=vocab_size, d_model=d_model, max_ctx=max_ctx)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))
        self._ablation = "none"

        self._x7_evidence = nn.Linear(d_model, d_model, bias=False) if "P-Ref" in architecture else None
        self._x7_evidence_gate = nn.Parameter(torch.tensor(0.2)) if self._x7_evidence is not None else None
        self._x7_donor = nn.Linear(d_model, d_model, bias=False) if "D-GRAFT" in architecture else None
        self._x7_donor_gate = nn.Linear(d_model, 1) if self._x7_donor is not None else None
        if self._x7_donor is not None:
            nn.init.zeros_(self._x7_donor.weight)
        if self._x7_donor_gate is not None:
            nn.init.zeros_(self._x7_donor_gate.weight)
            nn.init.zeros_(self._x7_donor_gate.bias)

    def reset_episode(self) -> None:
        return None

    @contextmanager
    def ablate_mechanism(self, mode: str = "disable_pointer") -> Iterator[str]:
        old = self._ablation
        self._ablation = str(mode)
        try:
            yield str(mode)
        finally:
            self._ablation = old

    def forward(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        prompt_end_positions: torch.Tensor | None = None,
        action_positions: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        h = self.core.forward_hidden(token_ids, positions, attention_mask)
        bsz, seq_len = token_ids.shape
        end = prompt_end_positions if prompt_end_positions is not None else action_positions
        if end is None:
            end = (token_ids != UTF8.pad_id).sum(-1).sub(1).clamp_min(0)
        end = end.to(device=token_ids.device, dtype=torch.long)

        with torch.amp.autocast(token_ids.device.type, enabled=False):
            logits = self.lm_head(h.float()) + self.lm_bias.float()
            dec_h = h[torch.arange(bsz, device=token_ids.device), end].float()
            delta = torch.zeros((bsz, self.vocab_size), device=token_ids.device, dtype=torch.float32)

            if self._x7_evidence is not None and self._ablation not in ("disable_pointer", "disable_relation"):
                assert self._x7_evidence_gate is not None
                feat = torch.tanh(self._x7_evidence(dec_h)) * self._x7_evidence_gate.float()
                delta = delta + 0.1 * F.linear(feat, self.core.embedding.weight.float())

            if self._x7_donor is not None and self._ablation != "disable_donor":
                assert self._x7_donor_gate is not None
                idx = torch.arange(seq_len, device=token_ids.device).unsqueeze(0)
                valid_ctx = (token_ids != UTF8.pad_id) & (idx <= end.unsqueeze(1))
                emb = self.core.embedding(token_ids).float()
                ctx = (emb * valid_ctx.unsqueeze(-1)).sum(1) / valid_ctx.sum(1, keepdim=True).clamp_min(1)
                d_feat = self._x7_donor(dec_h + ctx)
                gate = torch.sigmoid(self._x7_donor_gate(dec_h))
                delta = delta + 0.08 * F.linear(gate * torch.tanh(d_feat), self.core.embedding.weight.float())

            after_prompt = torch.arange(seq_len, device=token_ids.device).unsqueeze(0) >= end.unsqueeze(1)
            logits = logits + after_prompt.unsqueeze(-1) * delta.unsqueeze(1)
            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()

        return {
            "logits": log_p,
            "log_p_unified": log_p,
            "p_unified": p,
            "decision_hidden": dec_h,
            "uncertainties": torch.full((bsz, 2), 0.5, device=token_ids.device),
        }

    @torch.no_grad()
    def generate_bytes_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes_list: Sequence[int] | None = None,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
        stop_chars: Sequence[str] = ("\n",),
    ) -> list[dict[str, Any]]:
        if not prompts:
            return []
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        bounds = list(max_new_bytes_list) if max_new_bytes_list is not None else [32] * len(prompts)
        bsz = len(prompts)
        seqs = [
            ([UTF8.bos_id, *UTF8.encode(str(p)), UTF8.special(SpecialToken.ANSWER)])[-(self.max_ctx - int(b) - 2) :]
            for p, b in zip(prompts, bounds)
        ]
        prompt_ends = [len(s) - 1 for s in seqs]
        gen: list[list[int]] = [[] for _ in range(bsz)]
        lp_sums = [0.0] * bsz
        done = [False] * bsz
        eos_done = [False] * bsz

        for step_i in range(max(bounds)):
            active = [i for i in range(bsz) if not done[i] and step_i < bounds[i]]
            if not active:
                break
            cur = [seqs[i] + gen[i] for i in active]
            max_l = max(len(s) for s in cur)
            toks = torch.zeros((len(active), max_l), dtype=torch.long, device=dev)
            last_pos = torch.zeros((len(active),), dtype=torch.long, device=dev)
            ends = torch.tensor([prompt_ends[i] for i in active], dtype=torch.long, device=dev)
            for r, s in enumerate(cur):
                toks[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                last_pos[r] = len(s) - 1
            pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
            out = self.forward(toks, pos, mask, prompt_end_positions=ends)
            row_lp = out["log_p_unified"][torch.arange(len(active), device=dev), last_pos].float().detach().cpu()
            for r, oi in enumerate(active):
                sc = row_lp[r].clone()
                sc[UTF8.pad_id] = -1e9
                sc[UTF8.bos_id] = -1e9
                nxt = int(torch.argmax(sc).item())
                lp_sums[oi] += float(row_lp[r, nxt].item())
                if nxt in (UTF8.eos_id, UTF8.special(SpecialToken.ANSWER)) or UTF8.is_ascii_stop_token(nxt, stop_chars):
                    done[oi] = True
                    eos_done[oi] = True
                else:
                    gen[oi].append(nxt)
        if was_training:
            self.train()
        results: list[dict[str, Any]] = []
        for i in range(bsz):
            clean = [t for t in gen[i] if 4 <= t < 260]
            txt, valid_utf8 = UTF8.decode_lossy(clean, strip_special=True)
            denom = max(1, len(clean) + int(eos_done[i]))
            results.append(
                {
                    "text": txt.strip(),
                    "valid_utf8": bool(valid_utf8),
                    "terminated_by_eos": bool(eos_done[i]),
                    "generated_bytes": len(clean),
                    "seq_log_prob": float(lp_sums[i]),
                    "mean_token_prob": float(math.exp(max(-30.0, min(0.0, lp_sums[i] / denom)))),
                }
            )
        return results


@contextmanager
def swap_core_hidden_context(
    model: nn.Module,
    donor_prompt: str | None,
    mode: str = "donor",
    *,
    seed: int = 0,
) -> Iterator[None]:
    """Swap recipient decision hidden state in `model.core.forward_hidden` across same/donor/null/sham."""
    core = model.core
    dev = next(model.parameters()).device
    if donor_prompt is None or mode == "same":
        source = torch.zeros((int(getattr(model, "d_model", 32)),), device=dev)
    else:
        ids = [UTF8.bos_id, *UTF8.encode(donor_prompt), UTF8.special(SpecialToken.ANSWER)]
        toks = torch.tensor([ids[-max(8, int(getattr(model, "max_ctx", 512)) - 2) :]], dtype=torch.long, device=dev)
        pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
        with torch.no_grad():
            source = core.forward_hidden(toks, pos, mask)[0, -1].detach().float()

    had_override = "forward_hidden" in core.__dict__
    old_override = core.__dict__.get("forward_hidden")
    original = core.forward_hidden
    g = torch.Generator(device="cpu").manual_seed(int(seed))

    def _intervene(token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor):
        h = original(token_ids, positions, attention_mask)
        if mode == "same":
            return h
        out = h.clone()
        ans_id = UTF8.special(SpecialToken.ANSWER)
        grid = torch.arange(token_ids.shape[1], device=token_ids.device).unsqueeze(0)
        end = torch.where(token_ids == ans_id, grid, torch.zeros_like(grid)).max(-1).values
        rec = out[torch.arange(out.shape[0], device=out.device), end].float()
        if mode == "donor":
            rep = source.to(device=out.device, dtype=torch.float32).expand_as(rec)
        elif mode == "null":
            rep = torch.zeros_like(rec)
        elif mode == "magnitude_sham":
            noise = torch.randn(rec.shape, generator=g, device="cpu").to(rec.device)
            rep = F.normalize(noise, dim=-1) * rec.norm(dim=-1, keepdim=True)
        else:
            raise ValueError(f"Unknown swap mode: {mode!r}")
        out[torch.arange(out.shape[0], device=out.device), end] = rep.to(dtype=out.dtype)
        return out

    core.forward_hidden = _intervene  # type: ignore[method-assign]
    try:
        yield
    finally:
        if had_override:
            core.forward_hidden = old_override  # type: ignore[method-assign]
        else:
            delattr(core, "forward_hidden")


def compute_reference_objective_losses(
    model: nn.Module,
    raw_batch: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    objective: str = "gauntlet-ce-v1",
    reduction: str = "example",
    max_length: int = 256,
) -> dict[str, Any]:
    """Branch-independent reference CE and action-choice objective matching X7/X7B result schema."""
    cases = list(raw_batch["cases"]) if isinstance(raw_batch, Mapping) and "cases" in raw_batch else list(raw_batch)
    dev = next(model.parameters()).device
    rows = [
        encode_byte_prompt_and_target(str(c["prompt"]), str(c["private_gold"]["typed_target"]), max_length=max_length)
        for c in cases
    ]
    width = max(len(r[0]) for r in rows)
    toks = torch.zeros((len(rows), width), dtype=torch.long, device=dev)
    elig = torch.zeros((len(rows), width), dtype=torch.bool, device=dev)
    for i, (ids, m, _) in enumerate(rows):
        toks[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
        elig[i, : len(m)] = torch.tensor(m, dtype=torch.bool, device=dev)
    pos, attn = packed_layout(torch.zeros_like(toks), torch_module=torch)
    ends = torch.tensor([r[2] for r in rows], dtype=torch.long, device=dev)
    out = model(toks, pos, attn, prompt_end_positions=ends)
    logp = out["log_p_unified"]
    nll = F.nll_loss(logp[:, :-1].float().reshape(-1, logp.size(-1)), toks[:, 1:].reshape(-1), reduction="none").view(len(rows), -1)
    mask = elig[:, 1:].float()
    if reduction == "token":
        ce_t = (nll * mask).sum() / mask.sum().clamp_min(1)
    elif reduction == "example":
        ce_t = ((nll * mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
    else:
        raise ValueError(f"Invalid reduction: {reduction!r}")

    total_t = ce_t
    if objective in ("gauntlet-action-choice-v1", "action-choice-x7b-v1"):
        act_losses = []
        for c in cases:
            legal = list(c.get("allowed_operations", ()))
            gold_op = str(c.get("private_gold", {}).get("gold_op", ""))
            if gold_op not in legal or len(legal) < 2:
                continue
            cands = ["ANSWER:" if a == "ANSWER" else str(a) for a in legal]
            eos = [False] * len(cands)
            scores = batched_byte_candidate_scores(model, str(c["prompt"]), cands, max_length=max_length, include_eos=eos)
            target = torch.tensor([1.0 if a == gold_op else 0.0 for a in legal], dtype=torch.float32, device=scores.device)
            act_losses.append(-(target * torch.log_softmax(scores, 0)).sum())
        if act_losses:
            total_t = ce_t + 0.2 * torch.stack(act_losses).mean()

    return {
        "total_loss_t": total_t,
        "total_loss": float(total_t.detach().item()),
        "ce_loss": float(ce_t.detach().item()),
        "byte_ce_t": ce_t,
    }


def _optional_attr(module_name: str, attr: str) -> Any | None:
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, attr)
    except Exception:  # noqa: BLE001
        return None


def build_gauntlet_model(architecture: str = "Base", scale: str = "tiny", *, seed: int = 7) -> nn.Module:
    """Build X7CognitiveModel when `experiments.x7` is present (and scale!='reference'), else GauntletReferenceByteModel."""
    if str(scale).lower() != "reference":
        fn = _optional_attr("experiments.x7.models", "build_x7_model")
        if fn is not None:
            return fn(architecture, scale, seed=seed)
    return GauntletReferenceByteModel(architecture=architecture, seed=seed)


def get_default_objective_fn() -> tuple[Callable[..., Mapping[str, Any]], str]:
    """Return X7B objective when available, else branch-independent reference objective."""
    x7b_fn = _optional_attr("experiments.x7b.math", "compute_x7b_objective_losses")
    if x7b_fn is not None:
        return x7b_fn, "pure-ce-x7b-v1"
    x7_fn = _optional_attr("experiments.x7.objectives", "compute_x7_objective_losses")
    if x7_fn is not None:
        return x7_fn, "pure-ce"
    return compute_reference_objective_losses, "gauntlet-ce-v1"
