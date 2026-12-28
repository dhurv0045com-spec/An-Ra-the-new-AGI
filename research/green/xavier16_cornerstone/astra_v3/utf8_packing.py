"""Lossless UTF-8 Byte Codec, Strict 4-Way Output Contract & Intact Block-Masked Packing.

Vocab layout (`VOCAB_SIZE = 260`):
  - `0..255`: raw UTF-8 bytes (0x00 NUL preserved distinctly!)
  - `256`: `PAD` (strictly outside byte range)
  - `257`: `BOS`
  - `258`: `EOS`
  - `259`: `SEP` (separates prompt from response — unambiguous even for arbitrary UTF-8!)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
import re
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VOCAB_SIZE = 260
PAD = 256
BOS = 257
EOS = 258
SEP = 259

W_PROMPT = 0.15
W_TRACE = 0.70
W_ANSWER = 2.00

FMT_DIRECT_TAG = "[FMT:DIRECT] "
FMT_TRACE_TAG = "[FMT:TRACE] "


def encode_utf8_bytes(text: str) -> list[int]:
    """Lossless UTF-8 byte encoding preserving NUL, accents, Hindi, emoji, and code-switching."""
    return list(text.encode("utf-8", errors="strict"))


def decode_utf8_strict(token_ids: list[int]) -> dict[str, Any]:
    """Strict UTF-8 decoder stopping at EOS; tracks invalid UTF-8, specials, and truncation."""
    raw = bytearray()
    saw_eos = False
    bad_special = False
    for tid in token_ids:
        if tid == EOS:
            saw_eos = True
            break
        if tid in (PAD, BOS, SEP) or tid < 0 or tid >= 256:
            bad_special = True
            break
        raw.append(int(tid))
    if bad_special:
        return {"text": "", "valid_utf8": False, "saw_eos": saw_eos, "error": "SPECIAL_TOKEN_BEFORE_EOS"}
    if not saw_eos:
        return {"text": raw.decode("utf-8", errors="replace"), "valid_utf8": False, "saw_eos": False, "error": "NO_EOS_TRUNCATED"}
    try:
        txt = raw.decode("utf-8", errors="strict")
        return {"text": txt, "valid_utf8": True, "saw_eos": True, "error": None}
    except UnicodeDecodeError:
        return {"text": "", "valid_utf8": False, "saw_eos": True, "error": "INVALID_UTF8"}


@dataclass(frozen=True)
class EpisodeSpec:
    world_id: str
    rule_id: str
    prompt: str
    trace: str
    answer: str
    domain_mod: int = 7
    split: str = "train"
    is_abstain: bool = False
    n_interventions: int = 1


def _build_episode_tokens(
    ep: EpisodeSpec,
    *,
    fmt: str = "direct",
    rng: random.Random | None = None,
) -> tuple[list[int], list[float], list[int], int]:
    """Encode one intact episode under `direct`, `trace`, or explicitly tagged `mixed`."""
    use_fmt = fmt
    if fmt == "mixed":
        use_fmt = (rng.choice(("direct", "trace")) if rng is not None else "direct")
        prefix = FMT_DIRECT_TAG if use_fmt == "direct" else FMT_TRACE_TAG
    else:
        prefix = ""

    pt = encode_utf8_bytes(prefix + ep.prompt)
    toks = [BOS] + pt + [SEP]
    wts = [0.0] + [W_PROMPT] * len(pt) + [0.0]
    ans_m = [0] * len(toks)

    if use_fmt == "trace":
        tr_b = encode_utf8_bytes(f"T:{ep.trace}|A:")
        toks.extend(tr_b)
        wts.extend([W_TRACE] * len(tr_b))
        ans_m.extend([0] * len(tr_b))

    an_b = encode_utf8_bytes(ep.answer) + [EOS]
    toks.extend(an_b)
    wts.extend([W_ANSWER] * len(an_b))
    ans_m.extend([1] * (len(an_b) - 1) + [0])
    return toks, wts, ans_m, len(an_b) - 1


@dataclass
class IntactPackedShard:
    """Block-diagonal document-masked shard with exact exposure provenance."""

    tokens: torch.Tensor       # [N, seq_len + 1] int32
    weights: torch.Tensor      # [N, seq_len + 1] float32
    answer_mask: torch.Tensor  # [N, seq_len + 1] uint8
    doc_ids: torch.Tensor      # [N, seq_len + 1] int32 (distinct per episode; -1 for PAD)
    row_world_ids: list[list[str]]
    stage: str
    fmt: str
    packing_mode: str  # "intact_block_masked" | "legacy_unmasked"
    data_regime: str   # "static" | "resampled_same_worlds" | "fresh_worlds"
    seq_len: int
    total_episodes: int
    fragmented_episodes: int
    unique_worlds: int
    effective_answer_labels: int
    real_tokens: int
    total_slots: int
    padding_tokens: int
    bytes_truncated: int
    prompt_hashes: frozenset[str]

    @property
    def n_rows(self) -> int:
        return int(self.tokens.size(0))

    @property
    def fragmentation_rate(self) -> float:
        return float(self.fragmented_episodes) / max(1, self.total_episodes)

    def sample_batch(
        self,
        rng: random.Random,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Return `(inp, tgt, wt, ans_mask, doc_ids_inp, row_ids)`."""
        row_ids = [rng.randrange(self.n_rows) for _ in range(batch_size)]
        idx = torch.tensor(row_ids, dtype=torch.long)
        t = self.tokens[idx].to(device, dtype=torch.long)
        w = self.weights[idx].to(device, dtype=torch.float32)
        a = self.answer_mask[idx].to(device, dtype=torch.float32)
        d = self.doc_ids[idx].to(device, dtype=torch.long)
        return t[:, :-1], t[:, 1:], w[:, 1:], a[:, 1:], d[:, :-1], row_ids

    def to_meta(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "fmt": self.fmt,
            "packing_mode": self.packing_mode,
            "data_regime": self.data_regime,
            "n_rows": self.n_rows,
            "seq_len": self.seq_len,
            "total_episodes": self.total_episodes,
            "fragmented_episodes": self.fragmented_episodes,
            "fragmentation_rate": round(self.fragmentation_rate, 6),
            "unique_worlds": self.unique_worlds,
            "effective_answer_labels": self.effective_answer_labels,
            "real_tokens": self.real_tokens,
            "padding_tokens": self.padding_tokens,
            "padding_fraction": round(self.padding_tokens / max(1, self.total_slots), 6),
            "bytes_truncated": self.bytes_truncated,
            "context_bytes_per_answer": round(self.real_tokens / max(1, self.effective_answer_labels), 2),
        }


def build_intact_shard(
    episodes: list[EpisodeSpec],
    *,
    stage: str,
    fmt: str = "direct",
    packing_mode: str = "intact_block_masked",
    data_regime: str = "static",
    n_rows: int = 128,
    seq_len: int = 192,
    seed: int = 16201,
) -> IntactPackedShard:
    """Pack episodes either intact with `doc_ids` block-diagonal masking OR legacy contiguous stream."""
    rng = random.Random(seed)
    cap = seq_len + 1
    tok_buf = np.full((n_rows, cap), PAD, dtype=np.int32)
    wt_buf = np.zeros((n_rows, cap), dtype=np.float32)
    am_buf = np.zeros((n_rows, cap), dtype=np.uint8)
    doc_buf = np.full((n_rows, cap), -1, dtype=np.int32)
    row_wids: list[list[str]] = [[] for _ in range(n_rows)]
    prompt_hashes: set[str] = set()
    world_set: set[str] = set()
    total_eps = 0
    frag_eps = 0
    eff_ans = 0
    bytes_trunc = 0

    if not episodes:
        raise ValueError("Cannot build shard from empty episodes list")

    def _next_ep(idx_seq: int) -> EpisodeSpec:
        if data_regime == "static":
            return episodes[idx_seq % len(episodes)]
        return episodes[rng.randrange(len(episodes))]

    if packing_mode == "intact_block_masked":
        ep_cursor = 0
        for r in range(n_rows):
            pos = 0
            doc_id = 0
            while pos < cap:
                ep = _next_ep(ep_cursor)
                ep_cursor += 1
                et, ew, ea, n_ans = _build_episode_tokens(ep, fmt=fmt, rng=rng)
                if len(et) > cap:
                    # Single episode exceeds row: skip instead of silently breaking prefix!
                    if pos == 0:
                        bytes_trunc += len(et) - cap
                        et, ew, ea = et[:cap], ew[:cap], ea[:cap]
                        frag_eps += 1
                    else:
                        break
                elif pos + len(et) > cap:
                    break
                L = len(et)
                tok_buf[r, pos : pos + L] = et
                wt_buf[r, pos : pos + L] = ew
                am_buf[r, pos : pos + L] = ea
                doc_buf[r, pos : pos + L] = doc_id
                row_wids[r].append(ep.world_id)
                world_set.add(ep.world_id)
                prompt_hashes.add(hashlib.sha256(ep.prompt.encode("utf-8")).hexdigest())
                total_eps += 1
                eff_ans += n_ans
                doc_id += 1
                pos += L
    else:
        # Legacy contiguous stream (allows cross-row splits & NO doc masking!) for Wave-1 comparison
        cur_t: list[int] = []
        cur_w: list[float] = []
        cur_a: list[int] = []
        cur_d: list[int] = []
        ep_cursor = 0
        for r in range(n_rows):
            while len(cur_t) < cap:
                ep = _next_ep(ep_cursor)
                ep_cursor += 1
                et, ew, ea, n_ans = _build_episode_tokens(ep, fmt=fmt, rng=rng)
                cur_t.extend(et); cur_w.extend(ew); cur_a.extend(ea)
                cur_d.extend([0] * len(et))  # Single shared doc_id = no cross-doc isolation!
                row_wids[r].append(ep.world_id)
                world_set.add(ep.world_id)
                prompt_hashes.add(hashlib.sha256(ep.prompt.encode("utf-8")).hexdigest())
                total_eps += 1
                eff_ans += n_ans
            tok_buf[r, :] = cur_t[:cap]
            wt_buf[r, :] = cur_w[:cap]
            am_buf[r, :] = cur_a[:cap]
            doc_buf[r, :] = cur_d[:cap]
            # Check fragmentation: row starts mid-episode if first token != BOS
            if tok_buf[r, 0] != BOS:
                frag_eps += 1
            del cur_t[:cap], cur_w[:cap], cur_a[:cap], cur_d[:cap]

    inp_v = tok_buf[:, :-1]
    pad_toks = int((inp_v == PAD).sum())
    total_slots = int(inp_v.size)
    return IntactPackedShard(
        tokens=torch.from_numpy(tok_buf),
        weights=torch.from_numpy(wt_buf),
        answer_mask=torch.from_numpy(am_buf),
        doc_ids=torch.from_numpy(doc_buf),
        row_world_ids=row_wids,
        stage=stage,
        fmt=fmt,
        packing_mode=packing_mode,
        data_regime=data_regime,
        seq_len=seq_len,
        total_episodes=total_eps,
        fragmented_episodes=frag_eps,
        unique_worlds=len(world_set),
        effective_answer_labels=eff_ans,
        real_tokens=total_slots - pad_toks,
        total_slots=total_slots,
        padding_tokens=pad_toks,
        bytes_truncated=bytes_trunc,
        prompt_hashes=frozenset(prompt_hashes),
    )


def _greedy_gen_ids(
    model: nn.Module,
    prefix_ids: list[int],
    dev: torch.device,
    *,
    max_new_tokens: int = 32,
    max_seq: int = 320,
) -> tuple[list[int], float, float]:
    """Return `(generated_token_ids, prob_pipe_or_T_first, prob_gold_first_placeholder)`."""
    ids = list(prefix_ids[-(max_seq - max_new_tokens) :])
    gen: list[int] = []
    first_probs = None
    with torch.inference_mode():
        for step in range(max_new_tokens):
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            doc = torch.zeros_like(x)
            if hasattr(model, "forward_with_meta"):
                try:
                    lg = model.forward_with_meta(x, doc_ids=doc)["logits"]
                except TypeError:
                    lg = model.forward_with_meta(x)["logits"]
            else:
                lg = model(x)
            lp = F.softmax(lg[0, -1, :].float(), dim=-1)
            if step == 0:
                first_probs = lp
            nxt = int(lp.argmax().item())
            gen.append(nxt)
            ids.append(nxt)
            if nxt == EOS:
                break
    pipe_or_t = float(first_probs[ord("|")].item() + first_probs[ord("T")].item()) if first_probs is not None else 0.0
    return gen, pipe_or_t, (float(first_probs[0].item()) if first_probs is not None else 0.0)


def _strict_parse_trace(text: str) -> tuple[bool, str | None]:
    """Declared strict parser for `T:<trace>|A:<answer>` — NEVER extracts last number from junk."""
    m = re.fullmatch(r"T:[^|]+?\|A:([0-9?]+|NONE)", text)
    if not m:
        return False, None
    return True, m.group(1)


def eval_4way_contract(
    model: nn.Module,
    episodes: list[EpisodeSpec],
    dev: torch.device,
    *,
    max_new_direct: int = 12,
    max_new_trace: int = 64,
) -> dict[str, Any]:
    """Evaluate identical semantic episodes under ALL 4 output contracts honestly:
      1. `direct_bare`         : `<BOS> prompt <SEP>` -> exact answer + EOS
      2. `free_trace`          : `<BOS> prompt <SEP>` -> `T:...|A:ans` + EOS (strict parser)
      3. `forced_answer_marker`: `<BOS> prompt <SEP> A:` -> answer + EOS
      4. `teacher_forced_gold` : `<BOS> prompt <SEP> T:<GOLD>|A:` -> answer + EOS (PRIVILEGED_DIAGNOSTIC)
    """
    model.eval()
    max_seq = int(getattr(model, "max_seq", 320))
    res = {
        "direct_bare": {"hits": 0, "eos": 0, "invalid_utf8": 0, "pipe_or_T_mass_sum": 0.0, "gold_first_mass_sum": 0.0},
        "free_trace": {"hits": 0, "valid_trace": 0, "ans_given_valid": 0, "eos": 0, "truncated": 0},
        "forced_answer_marker": {"hits": 0, "eos": 0},
        "teacher_forced_gold": {"hits": 0, "eos": 0, "label": "PRIVILEGED_DIAGNOSTIC"},
    }
    n = max(1, len(episodes))
    for ep in episodes:
        pb = encode_utf8_bytes(ep.prompt)
        gold_first = encode_utf8_bytes(ep.answer)[0] if ep.answer else EOS
        base_prefix = [BOS] + pb + [SEP]

        # 1. Direct bare
        ids_1 = base_prefix[-(max_seq - max_new_direct) :]
        with torch.inference_mode():
            x0 = torch.tensor([ids_1], dtype=torch.long, device=dev)
            lg0 = model(x0)[0, -1, :].float()
            p0 = F.softmax(lg0, dim=-1)
            res["direct_bare"]["pipe_or_T_mass_sum"] += float(p0[ord("|")].item() + p0[ord("T")].item())
            res["direct_bare"]["gold_first_mass_sum"] += float(p0[gold_first].item())
        g1, _, _ = _greedy_gen_ids(model, base_prefix, dev, max_new_tokens=max_new_direct, max_seq=max_seq)
        d1 = decode_utf8_strict(g1)
        res["direct_bare"]["eos"] += int(d1["saw_eos"])
        res["direct_bare"]["invalid_utf8"] += int(not d1["valid_utf8"])
        res["direct_bare"]["hits"] += int(d1["valid_utf8"] and d1["text"] == ep.answer)

        # 2. Free trace (strict declared parser only)
        g2, _, _ = _greedy_gen_ids(model, base_prefix, dev, max_new_tokens=max_new_trace, max_seq=max_seq)
        d2 = decode_utf8_strict(g2)
        res["free_trace"]["eos"] += int(d2["saw_eos"])
        res["free_trace"]["truncated"] += int(d2["error"] == "NO_EOS_TRUNCATED")
        if d2["valid_utf8"]:
            ok_tr, parsed_ans = _strict_parse_trace(d2["text"])
            if ok_tr:
                res["free_trace"]["valid_trace"] += 1
                if parsed_ans == ep.answer:
                    res["free_trace"]["ans_given_valid"] += 1
                    res["free_trace"]["hits"] += 1

        # 3. Forced `A:` marker continuation
        p3 = base_prefix + encode_utf8_bytes("A:")
        g3, _, _ = _greedy_gen_ids(model, p3, dev, max_new_tokens=max_new_direct, max_seq=max_seq)
        d3 = decode_utf8_strict(g3)
        res["forced_answer_marker"]["eos"] += int(d3["saw_eos"])
        res["forced_answer_marker"]["hits"] += int(d3["valid_utf8"] and d3["text"] == ep.answer)

        # 4. Teacher-forced gold trace (PRIVILEGED_DIAGNOSTIC)
        p4 = base_prefix + encode_utf8_bytes(f"T:{ep.trace}|A:")
        g4, _, _ = _greedy_gen_ids(model, p4, dev, max_new_tokens=max_new_direct, max_seq=max_seq)
        d4 = decode_utf8_strict(g4)
        res["teacher_forced_gold"]["eos"] += int(d4["saw_eos"])
        res["teacher_forced_gold"]["hits"] += int(d4["valid_utf8"] and d4["text"] == ep.answer)

    vt = res["free_trace"]["valid_trace"]
    return {
        "n_cases": len(episodes),
        "direct_bare": {
            "exact_acc": round(res["direct_bare"]["hits"] / n, 5),
            "eos_rate": round(res["direct_bare"]["eos"] / n, 5),
            "invalid_utf8_rate": round(res["direct_bare"]["invalid_utf8"] / n, 5),
            "mean_first_mass_pipe_or_T": round(res["direct_bare"]["pipe_or_T_mass_sum"] / n, 5),
            "mean_first_mass_gold_byte": round(res["direct_bare"]["gold_first_mass_sum"] / n, 5),
        },
        "free_trace": {
            "exact_acc": round(res["free_trace"]["hits"] / n, 5),
            "trace_valid_rate": round(vt / n, 5),
            "ans_given_valid_trace": round(res["free_trace"]["ans_given_valid"] / max(1, vt), 5) if vt else None,
            "eos_rate": round(res["free_trace"]["eos"] / n, 5),
            "truncation_rate": round(res["free_trace"]["truncated"] / n, 5),
        },
        "forced_answer_marker": {
            "exact_acc": round(res["forced_answer_marker"]["hits"] / n, 5),
            "eos_rate": round(res["forced_answer_marker"]["eos"] / n, 5),
        },
        "teacher_forced_gold": {
            "label": "PRIVILEGED_DIAGNOSTIC",
            "exact_acc": round(res["teacher_forced_gold"]["hits"] / n, 5),
            "eos_rate": round(res["teacher_forced_gold"]["eos"] / n, 5),
        },
    }
