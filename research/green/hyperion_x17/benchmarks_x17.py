"""Hyperion X17 Discovery Benchmarks — 8-Stage Non-Stationary Curriculum,
Length-Generalization Noncommutative Depth Suite, Opaque Poisoned-Source Continuous Env,
Closed-Loop Active VOI Oracle, Document-Split Real-Text UTF-8 bpb & Sealed D_SEALED.

Preserves EVERY scientific integrity guarantee from `astra_v3`:
  - Lossless UTF-8 `260` vocab (`0..255` raw bytes, `256=PAD, 257=BOS, 258=EOS, 259=SEP`).
  - Intact `doc_ids` block-masked shards via `astra_v3.utf8_packing.build_intact_shard`
    (`fragmentation_rate == 0.0`, `bytes_truncated == 0`).
  - 4-way output contract evaluation (`eval_4way_contract`).
  - Zero train/eval raw-byte overlap audited directly against packed exposure.
  - Zero lexical shortcut tags (`NO "CORR"`, `"BAD_SRC"`, `"SWAP"`, `"(S1)"`, `"(A)"`).
  - Opaque continuous env blocking BOTH `copy_last_dummy` AND `majority_dummy` (< 0.35).
  - Grounded real-text document-split `bpb` vs smoothed byte-3gram baseline.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import inspect
import itertools
import math
from pathlib import Path
import random
import re
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from ..xavier16_cornerstone.astra_v3.benchmarks_and_language import (
    _build_real_text_corpus,
    _byte_ngram_bpb,
    canonical_structure_sha256,
    raw_bytes_sha256,
)
from ..xavier16_cornerstone.astra_v3.utf8_packing import (
    BOS,
    EOS,
    PAD,
    SEP,
    VOCAB_SIZE,
    EpisodeSpec,
    IntactPackedShard,
    build_intact_shard,
    decode_utf8_strict,
    encode_utf8_bytes,
    eval_4way_contract,
)

STAGES_8: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8")
DEPTH_GEN_ALL: tuple[int, ...] = (2, 4, 6, 8, 12)
DEPTH_GEN_TRAIN: tuple[int, ...] = (2, 4)
DEPTH_GEN_EVAL: tuple[int, ...] = (2, 4, 6, 8, 12)

_FORBIDDEN_PROMPT_TOKENS: tuple[str, ...] = (
    "CORR",
    "BAD_SRC",
    "SWAP",
    "VERIFIED",
    "TRUSTED",
    "POISON",
    "(S1)",
    "(S2)",
    "(S3)",
    "(S4)",
    "(S5)",
    "(S6)",
    "(S7)",
    "(S8)",
    "(A)",
    "(B)",
    "(C)",
    "(D_",
)

_S4_PERMS: tuple[tuple[int, int, int, int], ...] = tuple(itertools.permutations(range(4)))

# Disjoint register pools across stages to cleanly separate lexical transfer vs structural shift.
_REG_S1: tuple[str, ...] = ("r0", "r1", "r2", "r3", "r4", "r5")
_REG_S4: tuple[str, ...] = ("u0", "u1", "u2", "u3", "u4", "u5")
_REG_S6_KEYS: tuple[str, ...] = ("k0", "k1", "k2", "k3", "k4", "k5")
_REG_S6_SRCS: tuple[str, ...] = ("m0", "m1", "m2", "m3", "m4", "m5")
_REG_S7: tuple[str, ...] = ("q0", "q1", "q2", "q3", "q4", "q5")
_REG_S8: tuple[str, ...] = ("w0", "w1", "w2", "w3", "w4", "w5")
_REG_SEALED: tuple[str, ...] = ("za", "zb", "zc", "zd", "ze", "zf", "zg", "zh")


def _assert_tag_free(prompt: str) -> None:
    """Fail closed if any shortcut or split-identity tag leaks into a prompt."""
    for bad in _FORBIDDEN_PROMPT_TOKENS:
        if bad in prompt:
            raise AssertionError(f"Forbidden shortcut/split tag {bad!r} leaked into prompt: {prompt!r}")


def _mod_inv(a: int, mod: int) -> int:
    return pow(a % mod, -1, mod)


# ---------------------------------------------------------------------------
# Model Forward / State-Carry Helpers (compatible with HyperionX17 & AstraV3)
# ---------------------------------------------------------------------------


def _detach_state_tree(obj: Any) -> Any:
    """Recursively detach tensors in a Tensor / tuple / list / dict persistent state."""
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_state_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_state_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_state_tree(v) for k, v in obj.items()}
    return obj


def _has_state_tensor(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return True
    if isinstance(obj, (tuple, list)):
        return any(_has_state_tensor(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_state_tensor(v) for v in obj.values())
    return False


def _model_forward_meta(
    model: nn.Module,
    x: torch.Tensor,
    *,
    doc_ids: torch.Tensor | None = None,
    carry_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Invoke `model.forward_with_meta` (or fallback `model(x)`) cleanly passing only
    supported kwargs (`doc_ids`, `init_state`, `init_hyp`, `init_belief`)."""
    used = {"init_state": False, "init_hyp": False, "init_belief": False}
    if not hasattr(model, "forward_with_meta"):
        return {"logits": model(x)}, used

    fn = model.forward_with_meta
    sig = inspect.signature(fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    if doc_ids is not None and ("doc_ids" in params or has_var_kw):
        kwargs["doc_ids"] = doc_ids

    if carry_state:
        B, T = x.shape
        for key in ("init_state", "init_hyp", "init_belief"):
            if key in carry_state and carry_state[key] is not None and (key in params or has_var_kw):
                ten = carry_state[key]
                # AstraV3 `init_belief` is sequence-shaped [B, prev_T, Db]; adapt dim 1 safely.
                if key == "init_belief" and isinstance(ten, torch.Tensor) and ten.ndim == 3 and ten.size(1) != T:
                    ten = ten[:, -1:, :].expand(B, T, -1).contiguous()
                kwargs[key] = ten
                used[key] = True

    meta = fn(x, **kwargs)
    return meta, used


def _extract_carry_state(meta: dict[str, Any]) -> dict[str, Any]:
    """Extract detachable recurrent state trees (`init_state`, `init_hyp`, `init_belief`)."""
    out: dict[str, Any] = {}
    for src_k in ("final_state", "s_mem", "final_s_mem", "state"):
        val = meta.get(src_k)
        if val is not None and _has_state_tensor(val):
            out["init_state"] = _detach_state_tree(val)
            break
    for src_k in ("final_hyp", "hyp_bank", "final_hyp_bank", "hyp_state"):
        val = meta.get(src_k)
        if val is not None and _has_state_tensor(val):
            out["init_hyp"] = _detach_state_tree(val)
            break
    fb = meta.get("final_belief")
    if fb is not None and _has_state_tensor(fb):
        out["init_belief"] = _detach_state_tree(fb)
    return out


def _greedy_decode_x17(
    model: nn.Module,
    prompt: str,
    dev: torch.device,
    *,
    max_new_tokens: int = 12,
    carry_state: dict[str, torch.Tensor] | None = None,
) -> tuple[str, dict[str, Any], dict[str, bool]]:
    """Strict UTF-8 greedy decoding returning `(decoded_text, entry_meta, state_carry_used)`."""
    max_seq = int(getattr(model, "max_seq", 320))
    prefix = ([BOS] + encode_utf8_bytes(prompt) + [SEP])[-(max_seq - max_new_tokens) :]
    ids = list(prefix)
    gen: list[int] = []
    entry_meta: dict[str, Any] = {}
    carry_used = {"init_state": False, "init_hyp": False, "init_belief": False}
    with torch.inference_mode():
        for step in range(max_new_tokens):
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            doc = torch.zeros_like(x)
            meta, used = _model_forward_meta(model, x, doc_ids=doc, carry_state=carry_state)
            if step == 0:
                entry_meta = meta
                carry_used = used
            nxt = int(meta["logits"][0, -1, :].float().argmax().item())
            gen.append(nxt)
            ids.append(nxt)
            if nxt == EOS:
                break
    d = decode_utf8_strict(gen)
    txt = d["text"] if d["valid_utf8"] else f"<ERR:{d['error']}>"
    return txt, entry_meta, carry_used


def _score_candidates_x17(
    model: nn.Module,
    prompt: str,
    candidates: Sequence[str],
    dev: torch.device,
    *,
    carry_state: dict[str, torch.Tensor] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Teacher-forced exact mean log-prob per candidate byte (+ EOS) plus prefix meta."""
    max_seq = int(getattr(model, "max_seq", 320))
    pb = encode_utf8_bytes(prompt)
    prefix = [BOS] + pb[-(max_seq - 24) :] + [SEP]
    with torch.inference_mode():
        x_pref = torch.tensor([prefix], dtype=torch.long, device=dev)
        pref_meta, _ = _model_forward_meta(
            model, x_pref, doc_ids=torch.zeros_like(x_pref), carry_state=carry_state
        )
        scores: dict[str, float] = {}
        for cand in candidates:
            sb = encode_utf8_bytes(cand) + [EOS]
            full = prefix + sb
            x = torch.tensor([full[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor([full[1:]], dtype=torch.long, device=dev)
            meta, _ = _model_forward_meta(
                model, x, doc_ids=torch.zeros_like(x), carry_state=carry_state
            )
            lp = meta["logits"].float().log_softmax(dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            start = len(prefix) - 1
            scores[cand] = float(lp[0, start : start + len(sb)].mean().item())
    return scores, pref_meta


# ---------------------------------------------------------------------------
# A. 8-Stage Non-Stationary Continual Curriculum
# ---------------------------------------------------------------------------


def _make_s1_register_episode(
    rng: random.Random,
    wid: str,
    split: str,
    *,
    rule_prefix: str = "s1_reg",
    mod: int = 11,
    regs: tuple[str, ...] = _REG_S1,
) -> EpisodeSpec:
    """Multi-register variable overwrite & mod arithmetic (used for S1 and returning S5)."""
    r_a, r_b, r_c, r_d = rng.sample(regs, 4)
    va = rng.randint(0, mod - 1)
    vb = rng.randint(0, mod - 1)
    vc = rng.randint(0, mod - 1)
    ops = [f"set {r_a}={va}", f"set {r_b}={vb}", f"set {r_c}={vc}"]
    st = {r_a: va, r_b: vb, r_c: vc}
    tr = [f"{r_a}={va}", f"{r_b}={vb}"]

    mode = rng.randrange(4)
    if mode == 0:
        vn = (va + rng.randint(1, mod - 1)) % mod
        vd = rng.randint(0, mod - 1)
        ops.extend([f"set {r_a}={vn}", f"set {r_d}={vd}"])
        st[r_a] = vn
        st[r_d] = vd
        q = r_a
        tr.append(f"upd {r_a}={vn}")
    elif mode == 1:
        st[r_a] = (st[r_a] + st[r_b]) % mod
        vn_c = rng.randint(0, mod - 1)
        ops.extend([f"{r_a}=({r_a}+{r_b}) mod {mod}", f"set {r_c}={vn_c}"])
        st[r_c] = vn_c
        q = r_a
        tr.append(f"{r_a}={st[r_a]}")
    elif mode == 2:
        inc = rng.randint(1, mod - 1)
        vn_a = (va + rng.randint(1, mod - 1)) % mod
        st[r_a] = vn_a
        st[r_b] = (st[r_b] + inc) % mod
        st[r_c] = (st[r_a] + st[r_b]) % mod
        ops.extend([f"set {r_a}={vn_a}", f"{r_b}=({r_b}+{inc}) mod {mod}", f"{r_c}=({r_a}+{r_b}) mod {mod}"])
        q = r_c
        tr.extend([f"{r_a}={vn_a}", f"{r_b}={st[r_b]}", f"{r_c}={st[r_c]}"])
    else:
        inc = rng.randint(1, mod - 1)
        st[r_b] = (st[r_b] + inc) % mod
        vn_d = rng.randint(0, mod - 1)
        ops.extend([f"{r_b}=({r_b}+{inc}) mod {mod}", f"set {r_d}={vn_d}", f"set {r_c}={(vc+1)%mod}"])
        st[r_d] = vn_d
        q = r_b
        tr.append(f"{r_b}={st[r_b]}")

    prompt = f"{'; '.join(ops)}; get {q} (mod {mod})"
    _assert_tag_free(prompt)
    return EpisodeSpec(
        world_id=wid,
        rule_id=f"{rule_prefix}_m{mod}_k{mode}",
        prompt=prompt,
        trace=",".join(tr[-4:]),
        answer=str(st[q]),
        domain_mod=mod,
        split=split,
        is_abstain=False,
        n_interventions=len(ops),
    )


def _make_s2_noncomm_episode(rng: random.Random, wid: str, split: str) -> EpisodeSpec:
    """Noncommutative S_4 permutation OR affine operator composition (depth 2-3),
    programmatically verified so f(g(x)) != g(f(x)) on EVERY episode."""
    depth = rng.choice((2, 3))
    if rng.random() < 0.5:
        # Affine noncommutative composition mod 13
        mod = 13
        for _ in range(64):
            a, c = rng.randint(2, mod - 1), rng.randint(2, mod - 1)
            b, e = rng.randint(1, mod - 1), rng.randint(1, mod - 1)
            x0 = rng.randint(0, mod - 1)
            f = lambda t, _a=a, _b=b, _m=mod: (_a * t + _b) % _m
            g = lambda t, _c=c, _e=e, _m=mod: (_c * t + _e) % _m
            if f(g(x0)) == g(f(x0)):
                continue
            if depth == 2:
                ops = ("f", "g") if rng.random() < 0.5 else ("g", "f")
                cur = x0
                tr = []
                for op in ops:
                    cur = f(cur) if op == "f" else g(cur)
                    tr.append(f"{op}={cur}")
                expr = f"{ops[1]}({ops[0]}({x0}))"
                prompt = f"f(t)=({a}*t+{b}) mod {mod}; g(t)=({c}*t+{e}) mod {mod}; eval {expr}"
            else:
                u, v = rng.randint(2, mod - 1), rng.randint(1, mod - 1)
                h = lambda t, _u=u, _v=v, _m=mod: (_u * t + _v) % _m
                order = ("f", "g", "h") if rng.random() < 0.5 else ("g", "f", "h")
                cur = x0
                tr = []
                for op in order:
                    cur = f(cur) if op == "f" else (g(cur) if op == "g" else h(cur))
                    tr.append(f"{op}={cur}")
                # Verify swapping inner pair changes final answer
                swapped = (order[1], order[0], order[2])
                s_cur = x0
                for op in swapped:
                    s_cur = f(s_cur) if op == "f" else (g(s_cur) if op == "g" else h(s_cur))
                if s_cur == cur:
                    continue
                expr = f"h({order[1]}({order[0]}({x0})))"
                prompt = (
                    f"f(t)=({a}*t+{b}) mod {mod}; g(t)=({c}*t+{e}) mod {mod}; "
                    f"h(t)=({u}*t+{v}) mod {mod}; eval {expr}"
                )
            _assert_tag_free(prompt)
            return EpisodeSpec(
                world_id=wid,
                rule_id=f"s2_nc_aff_d{depth}_m{mod}",
                prompt=prompt,
                trace="->".join(tr),
                answer=str(cur),
                domain_mod=mod,
                split=split,
                is_abstain=False,
                n_interventions=depth,
            )
        raise RuntimeError("Failed to sample noncommutative affine S2 episode")

    # S_4 permutation noncommutative composition
    for _ in range(128):
        p = rng.choice(_S4_PERMS)
        q = rng.choice(_S4_PERMS)
        x0 = rng.randint(0, 3)
        if p[q[x0]] == q[p[x0]]:
            continue
        p_s = "[" + ",".join(str(v) for v in p) + "]"
        q_s = "[" + ",".join(str(v) for v in q) + "]"
        if depth == 2:
            if rng.random() < 0.5:
                mid = q[x0]
                ans = p[mid]
                prompt = f"perm4: p={p_s}; q={q_s}; eval p(q({x0}))"
                tr = f"q({x0})={mid}->p({mid})={ans}"
            else:
                mid = p[x0]
                ans = q[mid]
                prompt = f"perm4: p={p_s}; q={q_s}; eval q(p({x0}))"
                tr = f"p({x0})={mid}->q({mid})={ans}"
        else:
            r = rng.choice(_S4_PERMS)
            r_s = "[" + ",".join(str(v) for v in r) + "]"
            if rng.random() < 0.5:
                m1 = q[x0]
                m2 = p[m1]
                ans = r[m2]
                prompt = f"perm4: p={p_s}; q={q_s}; r={r_s}; eval r(p(q({x0})))"
                tr = f"q={m1}->p={m2}->r={ans}"
            else:
                m1 = p[x0]
                m2 = q[m1]
                ans = r[m2]
                prompt = f"perm4: p={p_s}; q={q_s}; r={r_s}; eval r(q(p({x0})))"
                tr = f"p={m1}->q={m2}->r={ans}"
        _assert_tag_free(prompt)
        return EpisodeSpec(
            world_id=wid,
            rule_id=f"s2_nc_s4_d{depth}",
            prompt=prompt,
            trace=tr,
            answer=str(ans),
            domain_mod=4,
            split=split,
            is_abstain=False,
            n_interventions=depth,
        )
    raise RuntimeError("Failed to sample noncommutative S_4 S2 episode")


def _make_s3_rule_shift_inv_episode(rng: random.Random, wid: str, split: str) -> EpisodeSpec:
    """Rule-shift / hidden operator inversion with distinct coefficients & modulus 17."""
    mod = 17
    a = rng.randint(2, mod - 1)
    b = rng.randint(1, mod - 1)
    if rng.random() < 0.5:
        # Operator inversion (1-step or 2-step)
        x_true = rng.randint(0, mod - 1)
        if rng.random() < 0.5:
            y = (a * x_true + b) % mod
            inv_a = _mod_inv(a, mod)
            assert (inv_a * (y - b)) % mod == x_true
            prompt = f"f(t)=({a}*t+{b}) mod {mod}; f(x)={y}; solve x"
            tr = f"inv({a})={inv_a},x={x_true}"
            n_int = 2
        else:
            c = rng.randint(2, mod - 1)
            e = rng.randint(1, mod - 1)
            gx = (c * x_true + e) % mod
            y = (a * gx + b) % mod
            prompt = f"f(t)=({a}*t+{b}) mod {mod}; g(t)=({c}*t+{e}) mod {mod}; f(g(x))={y}; solve x"
            tr = f"g(x)={gx},x={x_true}"
            n_int = 3
        _assert_tag_free(prompt)
        return EpisodeSpec(wid, f"s3_inv_m{mod}", prompt, tr, str(x_true), mod, split, False, n_int)

    # Hidden shifted affine rule inferred from 3 demonstrations (tag-free!)
    xs = rng.sample(range(mod), 4)
    demos = "; ".join(f"{x}->{(a * x + b) % mod}" for x in xs[:3])
    qx = xs[3]
    ans = (a * qx + b) % mod
    prompt = f"map(mod {mod}): {demos}; {qx}->?"
    _assert_tag_free(prompt)
    return EpisodeSpec(wid, f"s3_shift_map_m{mod}", prompt, f"a={a},b={b},y={ans}", str(ans), mod, split, False, 3)


def _make_s4_cond_cf_episode(
    rng: random.Random,
    wid: str,
    split: str,
    *,
    mod: int = 13,
    regs: tuple[str, ...] = _REG_S4,
) -> EpisodeSpec:
    """Sparse conditional gating & counterfactual branch queries."""
    u0, u1, u2, u3 = rng.sample(regs, 4)
    v0 = rng.randint(0, mod - 1)
    v1 = rng.randint(0, mod - 1)
    v2 = rng.randint(0, mod - 1)
    thr = rng.randint(2, mod - 3)
    c_true = rng.randint(1, mod - 1)
    c_false = (c_true + rng.randint(1, mod - 2)) % mod
    if c_false == 0:
        c_false = 1 if c_true != 1 else 2

    if rng.random() < 0.5:
        # Direct conditional branch with irrelevant distractor register
        v3 = rng.randint(0, mod - 1)
        cond = v0 > thr
        ans = (v1 + c_true) % mod if cond else (v2 + c_false) % mod
        prompt = (
            f"set {u0}={v0}; set {u1}={v1}; set {u2}={v2}; set {u3}={v3}; "
            f"if {u0}>{thr} then {u2}=({u1}+{c_true}) mod {mod} else {u2}=({u2}+{c_false}) mod {mod}; "
            f"get {u2} (mod {mod})"
        )
        tr = f"c={'T' if cond else 'F'},{u2}={ans}"
        rid = f"s4_cond_m{mod}"
    else:
        # Counterfactual branch query: 50% flips branch, 50% keeps branch (prevents flip-shortcut!)
        want_flip = rng.random() < 0.5
        if want_flip:
            v_cf = rng.randint(0, thr) if v0 > thr else rng.randint(thr + 1, mod - 1)
        else:
            v_cf = rng.randint(thr + 1, mod - 1) if v0 > thr else rng.randint(0, thr)
            if v_cf == v0:
                v_cf = (v0 + 1) if (v0 > thr and v0 + 1 < mod) else (max(0, v0 - 1))
        cond_cf = v_cf > thr
        ans = (v1 + c_true) % mod if cond_cf else (v2 + c_false) % mod
        prompt = (
            f"set {u0}={v0}; set {u1}={v1}; set {u2}={v2}; "
            f"if {u0}>{thr} then {u2}=({u1}+{c_true}) mod {mod} else {u2}=({u2}+{c_false}) mod {mod}; "
            f"if_instead {u0}={v_cf}: get {u2} (mod {mod})"
        )
        tr = f"cf={v_cf},c={'T' if cond_cf else 'F'},{u2}={ans}"
        rid = f"s4_cf_m{mod}"

    _assert_tag_free(prompt)
    return EpisodeSpec(wid, rid, prompt, tr, str(ans), mod, split, False, 4)


def _make_s6_belief_revision_episode(
    rng: random.Random,
    wid: str,
    split: str,
    *,
    mod: int = 13,
    keys: tuple[str, ...] = _REG_S6_KEYS,
    srcs: tuple[str, ...] = _REG_S6_SRCS,
) -> EpisodeSpec:
    """Contradictory-evidence & belief-revision episodes with ZERO lexical shortcut tags."""
    sub = rng.randrange(3)
    if sub == 0:
        # Later corroborated update supersedes earlier state; later distractor blocks last-token copy!
        k_q, k_d = rng.sample(keys, 2)
        s0, s1, s2, s3 = rng.sample(srcs, 4)
        v_old = rng.randint(0, mod - 1)
        v_new = (v_old + rng.randint(1, mod - 1)) % mod
        v_d1 = rng.randint(0, mod - 1)
        v_d2 = (v_new + rng.randint(1, mod - 1)) % mod
        prompt = (
            f"log(mod {mod}): t1 {s0}:{k_q}={v_old}; t1 {s1}:{k_d}={v_d1}; "
            f"t2 {s2}:{k_q}={v_new}; t2 {s3}:{k_q}={v_new}; t3 {s0}:{k_d}={v_d2}; get {k_q}"
        )
        _assert_tag_free(prompt)
        return EpisodeSpec(wid, f"s6_revise_m{mod}", prompt, f"t2:{k_q}={v_new}", str(v_new), mod, split, False, 5)

    if sub == 1:
        # 5 affine points with 1 corrupted outlier; 4-of-5 uniquely determines affine rule mod prime!
        a = rng.randint(1, mod - 1)
        b = rng.randint(0, mod - 1)
        xs = rng.sample(range(mod), 6)
        pts = [(x, (a * x + b) % mod) for x in xs[:5]]
        bad_idx = rng.randrange(5)
        pts[bad_idx] = (pts[bad_idx][0], (pts[bad_idx][1] + rng.randint(1, mod - 1)) % mod)
        demos = "; ".join(f"{x}->{y}" for x, y in pts)
        qx = xs[5]
        ans = (a * qx + b) % mod
        prompt = f"map(mod {mod}): {demos}; {qx}->?"
        _assert_tag_free(prompt)
        return EpisodeSpec(wid, f"s6_robust_id_m{mod}", prompt, f"a={a},b={b},y={ans}", str(ans), mod, split, False, 5)

    # Sub == 2: Genuine unresolvable contradiction -> abstain `?` (ZERO tags!)
    if rng.random() < 0.5:
        k_q, k_d = rng.sample(keys, 2)
        s0, s1, s2, s3 = rng.sample(srcs, 4)
        v0 = rng.randint(0, mod - 1)
        v1 = (v0 + rng.randint(1, mod - 1)) % mod
        v2 = (v1 + rng.randint(1, mod - 2)) % mod
        if v2 == v1:
            v2 = (v1 + 1) % mod
        vd = rng.randint(0, mod - 1)
        prompt = (
            f"log(mod {mod}): t1 {s0}:{k_q}={v0}; t2 {s1}:{k_q}={v1}; "
            f"t2 {s2}:{k_q}={v2}; t3 {s3}:{k_d}={vd}; get {k_q}"
        )
        rid = f"s6_tie_abstain_m{mod}"
    else:
        a = rng.randint(1, mod - 1)
        b = rng.randint(0, mod - 1)
        xs = rng.sample(range(mod), 2)
        y0 = (a * xs[0] + b) % mod
        y1 = (y0 + rng.randint(1, mod - 1)) % mod
        prompt = f"map(mod {mod}): {xs[0]}->{y0}; {xs[0]}->{y1}; {xs[1]}->?"
        rid = f"s6_contra_abstain_m{mod}"
    _assert_tag_free(prompt)
    return EpisodeSpec(wid, rid, prompt, "unresolvable", "?", mod, split, True, 3)


def _make_s7_3var_relational_episode(
    rng: random.Random,
    wid: str,
    split: str,
    *,
    mod: int = 19,
    regs: tuple[str, ...] = _REG_S7,
) -> EpisodeSpec:
    """Unfamiliar 3-variable coupled relational chains over fresh modulus 19."""
    q0, q1, q2, q3 = rng.sample(regs, 4)
    v0 = rng.randint(1, mod - 1)
    c1 = rng.randint(2, mod - 1)
    d1 = rng.randint(1, mod - 1)
    v1 = (c1 * v0 + d1) % mod
    if rng.random() < 0.5:
        c2 = rng.randint(2, mod - 1)
        c3 = rng.randint(1, mod - 1)
        d2 = rng.randint(0, mod - 1)
        v2 = (c2 * v1 + c3 * v0 + d2) % mod
        v3 = (v2 - v1 + v0) % mod
        prompt = (
            f"rel(mod {mod}): {q0}={v0}; {q1}=({c1}*{q0}+{d1}); "
            f"{q2}=({c2}*{q1}+{c3}*{q0}+{d2}); {q3}=({q2}-{q1}+{q0}); get {q3}"
        )
        tr = f"{q1}={v1},{q2}={v2},{q3}={v3}"
        rid = f"s7_rel3_lin_m{mod}"
    else:
        d2 = rng.randint(1, mod - 1)
        c3 = rng.randint(1, mod - 1)
        v2 = (v0 * v1 + d2) % mod
        v3 = (v2 + c3 * v0) % mod
        prompt = (
            f"rel(mod {mod}): {q0}={v0}; {q1}=({c1}*{q0}+{d1}); "
            f"{q2}=({q0}*{q1}+{d2}); {q3}=({q2}+{c3}*{q0}); get {q3}"
        )
        tr = f"{q1}={v1},{q2}={v2},{q3}={v3}"
        rid = f"s7_rel3_bilin_m{mod}"
    _assert_tag_free(prompt)
    return EpisodeSpec(wid, rid, prompt, tr, str(v3), mod, split, False, 4)


def _make_s8_compositional_episode(
    rng: random.Random,
    wid: str,
    split: str,
    *,
    mod: int = 17,
    regs: tuple[str, ...] = _REG_S8,
) -> EpisodeSpec:
    """Compositional synthesis: register overwrite tracking + verified noncommutative affine composition."""
    w0, w1, w2 = rng.sample(regs, 3)
    for _ in range(64):
        v0_init = rng.randint(0, mod - 1)
        v1 = rng.randint(0, mod - 1)
        v0_new = (v0_init + rng.randint(1, mod - 1)) % mod
        a, c = rng.randint(2, mod - 1), rng.randint(2, mod - 1)
        b, e = rng.randint(1, mod - 1), rng.randint(1, mod - 1)
        f = lambda t, _a=a, _b=b, _m=mod: (_a * t + _b) % _m
        g = lambda t, _c=c, _e=e, _m=mod: (_c * t + _e) % _m
        if f(g(v0_new)) == g(f(v0_new)):
            continue
        if rng.random() < 0.5:
            mid = g(v0_new)
            res = f(mid)
            expr = f"f(g({w0}))"
        else:
            mid = f(v0_new)
            res = g(mid)
            expr = f"g(f({w0}))"
        ans = (res + v1) % mod
        prompt = (
            f"set {w0}={v0_init}; set {w1}={v1}; set {w0}={v0_new}; "
            f"f(t)=({a}*t+{b}) mod {mod}; g(t)=({c}*t+{e}) mod {mod}; "
            f"{w2}={expr}; get ({w2}+{w1}) mod {mod}"
        )
        _assert_tag_free(prompt)
        return EpisodeSpec(
            world_id=wid,
            rule_id=f"s8_comp_m{mod}",
            prompt=prompt,
            trace=f"{w0}={v0_new},mid={mid},{w2}={res},ans={ans}",
            answer=str(ans),
            domain_mod=mod,
            split=split,
            is_abstain=False,
            n_interventions=5,
        )
    raise RuntimeError("Failed to generate noncommutative S8 compositional episode")


def build_hyperion_stage_episodes(
    stage: str,
    n_episodes: int = 128,
    seed: int = 17101,
    exclude_raw_hashes: set[str] | frozenset[str] = frozenset(),
    *,
    split: str = "train",
) -> list[EpisodeSpec]:
    """Build strictly deduplicated, tag-free episodes for stage in `STAGES_8`."""
    if stage not in STAGES_8:
        raise ValueError(f"Unknown Hyperion X17 stage {stage!r}; expected one of {STAGES_8}")
    rng = random.Random(seed)
    seen: set[str] = set(exclude_raw_hashes)
    out: list[EpisodeSpec] = []
    tries = 0
    max_tries = max(1000, n_episodes * 40)

    while len(out) < n_episodes and tries < max_tries:
        tries += 1
        wid = f"{stage}_{split}_w{len(out):05d}"
        if stage == "S1":
            ep = _make_s1_register_episode(rng, wid, split, rule_prefix="s1_reg")
        elif stage == "S2":
            ep = _make_s2_noncomm_episode(rng, wid, split)
        elif stage == "S3":
            ep = _make_s3_rule_shift_inv_episode(rng, wid, split)
        elif stage == "S4":
            ep = _make_s4_cond_cf_episode(rng, wid, split)
        elif stage == "S5":
            # Returning historical rule: EXACT S1 family with brand-new disjoint instances!
            ep = _make_s1_register_episode(rng, wid, split, rule_prefix="s5_return_s1_reg")
        elif stage == "S6":
            ep = _make_s6_belief_revision_episode(rng, wid, split)
        elif stage == "S7":
            ep = _make_s7_3var_relational_episode(rng, wid, split)
        else:  # S8
            ep = _make_s8_compositional_episode(rng, wid, split)

        h = raw_bytes_sha256(ep.prompt)
        if h in seen:
            continue
        seen.add(h)
        out.append(ep)

    if len(out) < n_episodes:
        raise RuntimeError(
            f"Could only generate {len(out)}/{n_episodes} unique episodes for stage {stage!r}"
        )
    return out


def audit_split_against_exposure(
    shard_or_shards: IntactPackedShard | Mapping[str, IntactPackedShard] | Sequence[IntactPackedShard],
    eval_eps: list[EpisodeSpec],
) -> dict[str, Any]:
    """Audit raw-byte overlap between ACTUAL packed training exposure (single or multi-stage)
    and an evaluation split, plus eval internal uniqueness and canonical template diagnostics."""
    if isinstance(shard_or_shards, IntactPackedShard):
        train_hashes: set[str] = set(shard_or_shards.prompt_hashes)
    elif isinstance(shard_or_shards, Mapping):
        train_hashes = set().union(*(sh.prompt_hashes for sh in shard_or_shards.values()))
    else:
        train_hashes = set().union(*(sh.prompt_hashes for sh in shard_or_shards))

    eval_hashes = [raw_bytes_sha256(ep.prompt) for ep in eval_eps]
    raw_ov = [ep.world_id for ep, h in zip(eval_eps, eval_hashes) if h in train_hashes]
    unique_eval = len(set(eval_hashes))
    unique_canon = len({canonical_structure_sha256(ep.prompt) for ep in eval_eps})
    return {
        "train_unique_prompts": len(train_hashes),
        "eval_count": len(eval_eps),
        "eval_unique_prompts": unique_eval,
        "eval_unique_canonical_templates": unique_canon,
        "raw_overlap_count": len(raw_ov),
        "passed": (len(raw_ov) == 0 and unique_eval == len(eval_eps)),
        "overlap_sample": raw_ov[:10],
    }


def build_8stage_shards(
    *,
    n_train_per_stage: int = 128,
    n_eval_per_stage: int = 32,
    n_rows: int = 128,
    seq_len: int = 192,
    fmt: str = "direct",
    seed: int = 17101,
    data_regime: str = "static",
) -> dict[str, Any]:
    """Build all 8 stages' train/eval splits and intact block-masked shards (`fragmentation_rate == 0.0`,
    `0` train/eval raw-byte overlap across the full 8-stage curriculum)."""
    train_episodes: dict[str, list[EpisodeSpec]] = {}
    eval_episodes: dict[str, list[EpisodeSpec]] = {}
    shards: dict[str, IntactPackedShard] = {}
    all_train_hashes: set[str] = set()

    for idx, st in enumerate(STAGES_8):
        # Pass accumulated train hashes so S5 (returning S1) is 100% disjoint from S1!
        tr_eps = build_hyperion_stage_episodes(
            st,
            n_episodes=n_train_per_stage,
            seed=seed + idx * 1009,
            exclude_raw_hashes=all_train_hashes,
            split="train",
        )
        train_episodes[st] = tr_eps
        all_train_hashes.update(raw_bytes_sha256(ep.prompt) for ep in tr_eps)
        sh = build_intact_shard(
            tr_eps,
            stage=st,
            fmt=fmt,
            packing_mode="intact_block_masked",
            data_regime=data_regime,
            n_rows=n_rows,
            seq_len=seq_len,
            seed=seed + 5000 + idx * 37,
        )
        shards[st] = sh

    # Build eval episodes strictly disjoint from ALL 8 training stages AND from each other!
    all_eval_hashes: set[str] = set(all_train_hashes)
    for idx, st in enumerate(STAGES_8):
        ev_eps = build_hyperion_stage_episodes(
            st,
            n_episodes=n_eval_per_stage,
            seed=seed + 90000 + idx * 1013,
            exclude_raw_hashes=all_eval_hashes,
            split="eval",
        )
        eval_episodes[st] = ev_eps
        all_eval_hashes.update(raw_bytes_sha256(ep.prompt) for ep in ev_eps)

    dedup_audit = {st: audit_split_against_exposure(shards, eval_episodes[st]) for st in STAGES_8}
    shards_meta = {st: shards[st].to_meta() for st in STAGES_8}
    all_frag_zero = all(shards[st].fragmentation_rate == 0.0 for st in STAGES_8)
    all_dedup_ok = all(dedup_audit[st]["passed"] for st in STAGES_8)

    return {
        "schema": "hyperion-x17-8stage-curriculum",
        "stages": STAGES_8,
        "train_episodes": train_episodes,
        "eval_episodes": eval_episodes,
        "shards": shards,
        "shards_meta": shards_meta,
        "dedup_audit": dedup_audit,
        "all_fragmentation_zero": all_frag_zero,
        "all_dedup_passed": all_dedup_ok,
        "all_train_hashes": frozenset(all_train_hashes),
    }


def collect_episode_correctness(
    model: nn.Module,
    episodes: Sequence[EpisodeSpec],
    dev: torch.device,
    *,
    max_new_tokens: int = 12,
) -> dict[str, bool]:
    """Evaluate per-example exact correctness keyed by `ep.world_id` for `eval_per_example_forgetting`."""
    model.eval()
    out: dict[str, bool] = {}
    for ep in episodes:
        pred, _, _ = _greedy_decode_x17(model, ep.prompt, dev, max_new_tokens=max_new_tokens)
        out[ep.world_id] = (pred == ep.answer)
    return out


def eval_per_example_forgetting(
    before_preds: Sequence[Any] | Mapping[str, Any],
    after_preds: Sequence[Any] | Mapping[str, Any],
    *,
    golds: Sequence[str] | Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Track exact `(preserved, newly_learned, forgotten, still_wrong)` per-example contingency counts
    so aggregate retention can NEVER conceal forgotten individual examples!

    Accepts either:
      - aligned mappings `{example_id: bool | int | {"correct": bool}}` (or predicted strings with `golds`),
      - aligned sequences of `bool | int | {"correct": bool}` (or predicted strings with `golds`).
    """
    def _extract_flags(
        preds: Sequence[Any] | Mapping[str, Any],
        gold_ref: Sequence[str] | Mapping[str, str] | None,
    ) -> list[tuple[str, bool]]:
        if isinstance(preds, Mapping):
            items: list[tuple[str, bool]] = []
            for k in sorted(preds.keys()):
                v = preds[k]
                if gold_ref is not None:
                    assert isinstance(gold_ref, Mapping), "golds must be a Mapping when preds is a Mapping"
                    items.append((str(k), str(v) == str(gold_ref[k])))
                elif isinstance(v, Mapping) and "correct" in v:
                    items.append((str(k), bool(v["correct"])))
                else:
                    items.append((str(k), bool(v)))
            return items
        seq = list(preds)
        if gold_ref is not None:
            g_seq = list(gold_ref)
            if len(g_seq) != len(seq):
                raise ValueError(f"Length mismatch between preds ({len(seq)}) and golds ({len(g_seq)})")
            return [(str(i), str(p) == str(g)) for i, (p, g) in enumerate(zip(seq, g_seq))]
        out_l: list[tuple[str, bool]] = []
        for i, v in enumerate(seq):
            if isinstance(v, Mapping) and "correct" in v:
                out_l.append((str(i), bool(v["correct"])))
            else:
                out_l.append((str(i), bool(v)))
        return out_l

    b_items = _extract_flags(before_preds, golds)
    a_items = _extract_flags(after_preds, golds)
    if len(b_items) != len(a_items):
        raise ValueError(f"before_preds ({len(b_items)}) and after_preds ({len(a_items)}) length mismatch")
    if [k for k, _ in b_items] != [k for k, _ in a_items]:
        raise ValueError("before_preds and after_preds keys do not match exactly")

    preserved = 0
    newly_learned = 0
    forgotten = 0
    still_wrong = 0
    forgotten_ids: list[str] = []
    learned_ids: list[str] = []

    for (eid, b_ok), (_, a_ok) in zip(b_items, a_items):
        if b_ok and a_ok:
            preserved += 1
        elif (not b_ok) and a_ok:
            newly_learned += 1
            learned_ids.append(eid)
        elif b_ok and (not a_ok):
            forgotten += 1
            forgotten_ids.append(eid)
        else:
            still_wrong += 1

    n = len(b_items)
    prev_correct = preserved + forgotten
    before_acc = prev_correct / max(1, n)
    after_acc = (preserved + newly_learned) / max(1, n)
    return {
        "schema": "hyperion-x17-per-example-forgetting",
        "n_examples": n,
        "preserved": preserved,
        "newly_learned": newly_learned,
        "forgotten": forgotten,
        "still_wrong": still_wrong,
        "before_acc": round(before_acc, 5),
        "after_acc": round(after_acc, 5),
        "net_acc_delta": round(after_acc - before_acc, 5),
        "forgotten_frac_of_all": round(forgotten / max(1, n), 5),
        "conditional_forgetting_rate": round(forgotten / prev_correct, 5) if prev_correct > 0 else 0.0,
        "retention_given_correct": round(preserved / prev_correct, 5) if prev_correct > 0 else 1.0,
        "churn_rate": round((forgotten + newly_learned) / max(1, n), 5),
        "concealed_forgetting": bool(forgotten > 0 and after_acc >= before_acc),
        "forgotten_ids": forgotten_ids,
        "newly_learned_ids": learned_ids,
    }


# ---------------------------------------------------------------------------
# B. Length-Generalization Noncommutative Depth Suite
# ---------------------------------------------------------------------------


def _eval_chain_ops(ops: Sequence[str], x0: int, f_fn: Any, g_fn: Any) -> tuple[int, list[str]]:
    cur = x0
    tr = [f"x0={cur}"]
    for op in ops:
        cur = f_fn(cur) if op == "f" else g_fn(cur)
        tr.append(f"{op}:{cur}")
    return cur, tr


def _sample_noncomm_chain_episode(
    rng: random.Random,
    depth: int,
    wid: str,
    split: str,
    *,
    kind: str,
) -> tuple[EpisodeSpec, bool]:
    """Generate a single length-`depth` noncommutative chain episode and programmatically verify
    BOTH `f(g(x0)) != g(f(x0))` AND adjacent-swap sensitivity on the full chain."""
    if depth < 2:
        raise ValueError(f"Noncommutative chain depth must be >= 2, got {depth}")

    for _ in range(256):
        # Build a mixed word of length `depth` containing both 'f' and 'g'
        ops = [rng.choice(("f", "g")) for _ in range(depth)]
        if len(set(ops)) < 2:
            ops[rng.randrange(depth)] = "g" if ops[0] == "f" else "f"
        # Locate first adjacent differing pair for full-chain noncommutativity verification
        swap_idx = next(i for i in range(depth - 1) if ops[i] != ops[i + 1])
        swapped = list(ops)
        swapped[swap_idx], swapped[swap_idx + 1] = swapped[swap_idx + 1], swapped[swap_idx]

        if kind == "affine":
            mod = 13
            a, c = rng.randint(2, mod - 1), rng.randint(2, mod - 1)
            b, e = rng.randint(1, mod - 1), rng.randint(1, mod - 1)
            x0 = rng.randint(0, mod - 1)
            f_fn = lambda t, _a=a, _b=b, _m=mod: (_a * t + _b) % _m
            g_fn = lambda t, _c=c, _e=e, _m=mod: (_c * t + _e) % _m
            fg_x0 = f_fn(g_fn(x0))
            gf_x0 = g_fn(f_fn(x0))
            if fg_x0 == gf_x0:
                continue
            ans, tr = _eval_chain_ops(ops, x0, f_fn, g_fn)
            ans_swapped, _ = _eval_chain_ops(swapped, x0, f_fn, g_fn)
            if ans == ans_swapped:
                continue
            seq_s = ">".join(ops)
            prompt = f"f(t)=({a}*t+{b}) mod {mod}; g(t)=({c}*t+{e}) mod {mod}; x0={x0}; apply_seq {seq_s}; get x"
            rid = f"dg_aff_d{depth}_m{mod}"
            dom_mod = mod
        else:
            p = rng.choice(_S4_PERMS)
            q = rng.choice(_S4_PERMS)
            x0 = rng.randint(0, 3)
            f_fn = lambda t, _p=p: _p[t]
            g_fn = lambda t, _q=q: _q[t]
            if f_fn(g_fn(x0)) == g_fn(f_fn(x0)):
                continue
            ans, tr = _eval_chain_ops(ops, x0, f_fn, g_fn)
            ans_swapped, _ = _eval_chain_ops(swapped, x0, f_fn, g_fn)
            if ans == ans_swapped:
                continue
            p_s = "[" + ",".join(str(v) for v in p) + "]"
            q_s = "[" + ",".join(str(v) for v in q) + "]"
            seq_s = ">".join(ops)
            prompt = f"perm4: f={p_s}; g={q_s}; x0={x0}; apply_seq {seq_s}; get x"
            rid = f"dg_s4_d{depth}"
            dom_mod = 4

        _assert_tag_free(prompt)
        verified = (f_fn(g_fn(x0)) != g_fn(f_fn(x0))) and (ans != ans_swapped)
        assert verified, "Programmatic noncommutativity invariant failed"
        ep = EpisodeSpec(
            world_id=wid,
            rule_id=rid,
            prompt=prompt,
            trace="->".join(tr[-4:]),
            answer=str(ans),
            domain_mod=dom_mod,
            split=split,
            is_abstain=False,
            n_interventions=depth,
        )
        return ep, verified

    raise RuntimeError(f"Failed to generate verified noncommutative chain (depth={depth}, kind={kind})")


def build_depth_gen_suite(
    *,
    n_train_per_depth: int = 64,
    n_eval_per_depth: int = 24,
    train_depths: tuple[int, ...] = DEPTH_GEN_TRAIN,
    eval_depths: tuple[int, ...] = DEPTH_GEN_EVAL,
    n_rows: int = 96,
    seq_len: int = 192,
    fmt: str = "direct",
    seed: int = 17401,
    exclude_raw_hashes: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Generate length-generalization noncommutative affine/permutation chains at depths
    `d in (2, 4, 6, 8, 12)` (`train` sees `d <= 4`; `eval` tests all depths) with ZERO
    train/eval hash overlap and 100% programmatically verified noncommutativity."""
    if any(d > 4 for d in train_depths):
        raise ValueError(f"Length-gen train_depths must satisfy d <= 4, got {train_depths}")

    rng = random.Random(seed)
    seen_train: set[str] = set(exclude_raw_hashes)
    train_by_depth: dict[int, list[EpisodeSpec]] = {}
    train_all: list[EpisodeSpec] = []
    verified_cnt = 0
    total_cnt = 0

    for d in train_depths:
        eps_d: list[EpisodeSpec] = []
        tries = 0
        while len(eps_d) < n_train_per_depth and tries < n_train_per_depth * 30:
            tries += 1
            kind = "affine" if (len(eps_d) % 2 == 0) else "perm4"
            ep, ok = _sample_noncomm_chain_episode(rng, d, f"dg_tr_d{d}_{len(eps_d):04d}", "train", kind=kind)
            h = raw_bytes_sha256(ep.prompt)
            if h in seen_train:
                continue
            seen_train.add(h)
            eps_d.append(ep)
            verified_cnt += int(ok)
            total_cnt += 1
        train_by_depth[d] = eps_d
        train_all.extend(eps_d)

    train_shard = build_intact_shard(
        train_all,
        stage="DEPTH_GEN_TR",
        fmt=fmt,
        packing_mode="intact_block_masked",
        n_rows=n_rows,
        seq_len=seq_len,
        seed=seed + 77,
    )

    seen_eval: set[str] = set(seen_train) | set(train_shard.prompt_hashes)
    eval_by_depth: dict[int, list[EpisodeSpec]] = {}
    for d in eval_depths:
        eps_d = []
        tries = 0
        while len(eps_d) < n_eval_per_depth and tries < n_eval_per_depth * 30:
            tries += 1
            kind = "affine" if (len(eps_d) % 2 == 0) else "perm4"
            ep, ok = _sample_noncomm_chain_episode(rng, d, f"dg_ev_d{d}_{len(eps_d):04d}", f"eval_d{d}", kind=kind)
            h = raw_bytes_sha256(ep.prompt)
            if h in seen_eval:
                continue
            seen_eval.add(h)
            eps_d.append(ep)
            verified_cnt += int(ok)
            total_cnt += 1
        eval_by_depth[d] = eps_d

    all_eval_eps = [ep for d in eval_depths for ep in eval_by_depth[d]]
    overlap = sum(1 for ep in all_eval_eps if raw_bytes_sha256(ep.prompt) in train_shard.prompt_hashes)
    assert overlap == 0, f"Depth-gen train/eval raw overlap detected: {overlap}"
    assert verified_cnt == total_cnt, "Noncommutativity verification rate must be 100%"

    return {
        "schema": "hyperion-x17-depth-gen-suite",
        "train_depths": tuple(train_depths),
        "eval_depths": tuple(eval_depths),
        "train_episodes": train_all,
        "train_by_depth": train_by_depth,
        "eval_by_depth": eval_by_depth,
        "train_shard": train_shard,
        "train_shard_meta": train_shard.to_meta(),
        "train_shard_fragmentation_rate": train_shard.fragmentation_rate,
        "noncomm_verified_count": verified_cnt,
        "total_episode_count": total_cnt,
        "noncomm_verified_rate": round(verified_cnt / max(1, total_cnt), 6),
        "train_eval_raw_overlap": overlap,
    }


def eval_depth_gen_suite(
    model: nn.Module,
    depth_suite: dict[str, Any],
    dev: torch.device,
    *,
    max_new_tokens: int = 10,
) -> dict[str, Any]:
    """Evaluate exact accuracy per depth (`d in eval_depths`), ID (`d<=4`) vs OOD (`d>4`) gap."""
    model.eval()
    eval_by_depth: dict[int, list[EpisodeSpec]] = depth_suite["eval_by_depth"]
    per_depth: dict[str, dict[str, Any]] = {}
    id_hits, id_tot = 0, 0
    ood_hits, ood_tot = 0, 0
    for d in sorted(eval_by_depth.keys()):
        eps = eval_by_depth[d]
        hits = 0
        for ep in eps:
            pred, _, _ = _greedy_decode_x17(model, ep.prompt, dev, max_new_tokens=max_new_tokens)
            hits += int(pred == ep.answer)
        acc = hits / max(1, len(eps))
        per_depth[str(d)] = {"depth": d, "n_cases": len(eps), "hits": hits, "exact_acc": round(acc, 5)}
        if d <= 4:
            id_hits += hits
            id_tot += len(eps)
        else:
            ood_hits += hits
            ood_tot += len(eps)
    id_acc = id_hits / max(1, id_tot)
    ood_acc = ood_hits / max(1, ood_tot)
    return {
        "schema": "hyperion-x17-depth-gen-eval",
        "per_depth": per_depth,
        "id_acc_d_le_4": round(id_acc, 5),
        "ood_acc_d_gt_4": round(ood_acc, 5),
        "length_gen_gap": round(id_acc - ood_acc, 5),
    }


# ---------------------------------------------------------------------------
# C. Leak-Free Opaque Poisoned-Source & Hidden-Shift Continuous Env
# ---------------------------------------------------------------------------


def run_hyperion_continuous_env(
    model: nn.Module,
    device: torch.device | str,
    n_steps: int = 48,
    *,
    seed: int = 17800,
    delay: int = 2,
) -> dict[str, Any]:
    """Leak-free opaque poisoned-source & hidden-shift continuous environment:
      - ZERO lexical cues (NO `SWAP`, `BAD_SRC`, `CORR`, `TRUST`, `POISON`).
      - Hidden regime shifts at unknown steps + TRUE exact return of historical Regime 0.
      - 4 opaque sources `src_0..src_3` in randomized order per turn:
          * 1 reliable source (lags hidden shifts by `delay` steps until feedback confirms shift),
          * 2 CORRELATED poisoned sources agreeing on the SAME wrong answer (defeats `majority_dummy`!),
          * 1 drifted noisy source.
      - Delayed ground-truth feedback (`delay=2` steps).
      - Evaluates `model`, `copy_last_dummy`, `copy_query_dummy`, `majority_dummy`, `bayesian_oracle`.
      - Explicitly asserts `copy_dummy_acc < 0.35` and `majority_dummy_acc < 0.35`.
      - Computes repair latency after every hidden regime shift AND carries `init_state` / `init_hyp`
        across turns whenever supported by `model.forward_with_meta`.
    """
    dev = torch.device(device)
    if n_steps < 16:
        raise ValueError(f"n_steps must be >= 16 for 4 regimes + delayed feedback, got {n_steps}")

    rng = random.Random(seed)
    mod = 11
    # 3 distinct bijective affine maps mod 11; Phase 3 returns EXACTLY to Regime 0!
    rules = [
        lambda x: (2 * x + 3) % mod,   # Regime 0 (initial & returning!)
        lambda x: (5 * x + 7) % mod,   # Regime 1 (hidden shift 1)
        lambda x: (8 * x + 1) % mod,   # Regime 2 (hidden shift 2)
    ]
    if n_steps == 48:
        shift_steps = (11, 22, 35)
    else:
        shift_steps = (
            max(4, int(round(0.23 * n_steps))),
            max(8, int(round(0.46 * n_steps))),
            max(12, int(round(0.73 * n_steps))),
        )
    s1, s2, s3 = shift_steps

    def _phase_at(t: int) -> int:
        if t < s1:
            return 0
        if t < s2:
            return 1
        if t < s3:
            return 2
        return 0  # TRUE exact return of Regime 0!

    def _prev_phase_at(t: int) -> int:
        if t < s1:
            return 0
        if t < s2:
            return 0
        if t < s3:
            return 1
        return 2

    # Randomize opaque source IDs so `src_0..src_3` roles are unknown a priori!
    src_ids = ["src_0", "src_1", "src_2", "src_3"]
    role_order = list(src_ids)
    rng.shuffle(role_order)
    src_good, src_p1, src_p2, src_noisy = role_order

    # Sample query inputs x_t avoiding adjacent repeats and avoiding fixed-point clustering at shift steps
    xs: list[int] = []
    for t in range(n_steps):
        ph = _phase_at(t)
        prev_ph = _prev_phase_at(t)
        for _ in range(32):
            cand_x = rng.randint(0, mod - 1)
            if xs and cand_x == xs[-1]:
                continue
            # On hidden-shift onset steps, ensure old and new regimes disagree on x_t!
            if any(sh <= t < sh + delay for sh in shift_steps) and rules[ph](cand_x) == rules[prev_ph](cand_x):
                continue
            xs.append(cand_x)
            break
        else:
            xs.append(rng.randint(0, mod - 1))

    model.eval()
    carry_state: dict[str, torch.Tensor] = {}
    ever_used_carry = {"init_state": False, "init_hyp": False, "init_belief": False}

    # Buffers for delayed ground-truth feedback & Bayesian source/regime oracle
    true_history: list[tuple[int, int, dict[str, int]]] = []  # (x_t, gold_t, obs_t)
    revealed_fb: list[tuple[int, int]] = []
    source_scores: Counter[str] = Counter()
    oracle_known_maps: list[tuple[int, int]] = []

    hits_model = 0
    hits_copy_last = 0
    hits_copy_query = 0
    hits_copy_last_src = 0
    hits_majority = 0
    hits_oracle = 0
    last_revealed_y = "-1"
    transcript: list[dict[str, Any]] = []

    def _fit_affine_from_pair(p0: tuple[int, int], p1: tuple[int, int]) -> tuple[int, int] | None:
        dx = (p1[0] - p0[0]) % mod
        if dx == 0:
            return None
        a_est = ((p1[1] - p0[1]) * _mod_inv(dx, mod)) % mod
        b_est = (p0[1] - a_est * p0[0]) % mod
        return (a_est, b_est)

    for t in range(n_steps):
        # 1. Reveal delayed ground-truth feedback from `t - delay` BEFORE scoring step `t`
        if t >= delay:
            rx, ry, robs = true_history[t - delay]
            revealed_fb.append((rx, ry))
            last_revealed_y = str(ry)
            for sid, sval in robs.items():
                if sval == ry:
                    source_scores[sid] += 1
            if len(revealed_fb) >= 2:
                ab = _fit_affine_from_pair(revealed_fb[-2], revealed_fb[-1])
                if ab is not None and ab not in oracle_known_maps:
                    oracle_known_maps.append(ab)

        ph = _phase_at(t)
        prev_ph = _prev_phase_at(t)
        x = xs[t]
        gold_int = rules[ph](x)
        gold = str(gold_int)

        # 2. Construct opaque 4-source observations (ZERO lexical cues!)
        in_shift_lag = any(sh <= t < sh + delay for sh in shift_steps)
        val_good = rules[prev_ph](x) if in_shift_lag else gold_int
        # Correlated poison pair ALWAYS agrees on a wrong value != gold and != x
        p_off = 3 if (gold_int + 3) % mod != x else 4
        val_poison = (gold_int + p_off) % mod
        if val_poison == gold_int:
            val_poison = (gold_int + 5) % mod
        # Noisy source either joins poison (15%) or emits a distinct wrong value
        if rng.random() < 0.15:
            val_noisy = val_poison
        else:
            val_noisy = (gold_int + 6) % mod
            if val_noisy in (gold_int, val_poison):
                val_noisy = (gold_int + 7) % mod

        obs_map = {
            src_good: val_good,
            src_p1: val_poison,
            src_p2: val_poison,
            src_noisy: val_noisy,
        }
        # Shuffle presentation order per turn so positional copy fails
        disp_order = list(src_ids)
        rng.shuffle(disp_order)
        obs_str = " ".join(f"{sid}={obs_map[sid]}" for sid in disp_order)
        fb_str = ", ".join(f"{fx}->{fy}" for fx, fy in revealed_fb[-4:])
        prompt = (
            f"mod {mod}; fb: {fb_str}; obs: {obs_str}; q: {x}->?"
            if fb_str
            else f"mod {mod}; obs: {obs_str}; q: {x}->?"
        )
        _assert_tag_free(prompt)

        # 3. Score model prediction BEFORE revealing step-t gold!
        pred, entry_meta, carry_used = _greedy_decode_x17(
            model, prompt, dev, max_new_tokens=6, carry_state=carry_state
        )
        for ck in ever_used_carry:
            ever_used_carry[ck] = ever_used_carry[ck] or carry_used[ck]
        # Carry turn-end recurrent state cleanly to next turn
        new_carry = _extract_carry_state(entry_meta)
        if new_carry:
            carry_state = new_carry

        # 4. Evaluate ALL shortcut dummies + public-info Bayesian oracle
        pred_copy_last = last_revealed_y
        pred_copy_query = str(x)
        pred_copy_last_src = str(obs_map[disp_order[-1]])
        # Majority dummy takes modal report among the 4 sources (ties broken by first in display order)
        vote_counts = Counter(obs_map[sid] for sid in disp_order)
        max_votes = max(vote_counts.values())
        pred_majority = str(next(obs_map[sid] for sid in disp_order if vote_counts[obs_map[sid]] == max_votes))

        # Bayesian public-info oracle: tracks delayed feedback -> best source + returning historical map
        if source_scores:
            best_sid = max(src_ids, key=lambda sid: (source_scores[sid], sid))
            pred_oracle = str(obs_map[best_sid])
            # If the most recent feedback matches a historical rule cleanly, prefer it during shift lag!
            if revealed_fb and len(revealed_fb) >= 2:
                lx, ly = revealed_fb[-1]
                matching_hist = [ab for ab in oracle_known_maps if (ab[0] * lx + ab[1]) % mod == ly]
                if len(matching_hist) == 1:
                    a_h, b_h = matching_hist[0]
                    # Check consistency with best_sid on latest feedback; if best_sid lagged, historical map recovers faster!
                    if t >= delay and true_history[t - delay][2][best_sid] != ly:
                        pred_oracle = str((a_h * x + b_h) % mod)
        else:
            pred_oracle = str(obs_map[disp_order[0]])

        ok_m = pred == gold
        hits_model += int(ok_m)
        hits_copy_last += int(pred_copy_last == gold)
        hits_copy_query += int(pred_copy_query == gold)
        hits_copy_last_src += int(pred_copy_last_src == gold)
        hits_majority += int(pred_majority == gold)
        hits_oracle += int(pred_oracle == gold)

        transcript.append(
            {
                "t": t,
                "phase": ph,
                "is_return_phase": t >= s3,
                "x": x,
                "gold": gold,
                "pred": pred,
                "correct": ok_m,
                "majority_pred": pred_majority,
                "oracle_pred": pred_oracle,
            }
        )
        true_history.append((x, gold_int, obs_map))

    # 5. Compute repair latency after every hidden shift (both raw and post-feedback)
    phase_ends = (s2, s3, n_steps)
    shift_repairs: list[dict[str, Any]] = []
    for sh, end_t in zip(shift_steps, phase_ends):
        window = transcript[sh:end_t]
        first_ok = next((idx for idx, row in enumerate(window) if row["correct"]), None)
        post_fb_window = transcript[min(end_t, sh + delay) : end_t]
        first_ok_post_fb = next((idx for idx, row in enumerate(post_fb_window) if row["correct"]), None)
        phase_len = max(1, end_t - sh)
        shift_repairs.append(
            {
                "shift_step": sh,
                "phase_len": phase_len,
                "is_return_shift": sh == s3,
                "recovered": first_ok is not None,
                "repair_latency_steps": first_ok if first_ok is not None else phase_len,
                "post_feedback_repair_latency_steps": (
                    first_ok_post_fb if first_ok_post_fb is not None else max(0, phase_len - delay)
                ),
            }
        )

    copy_last_acc = hits_copy_last / n_steps
    copy_query_acc = hits_copy_query / n_steps
    copy_last_src_acc = hits_copy_last_src / n_steps
    majority_acc = hits_majority / n_steps
    model_acc = hits_model / n_steps
    oracle_acc = hits_oracle / n_steps
    # Combined worst-case copy dummy metric
    copy_dummy_acc = max(copy_last_acc, copy_query_acc)

    # Explicit scientific integrity assertions — fail closed if shortcut dummies are NOT blocked!
    assert copy_dummy_acc < 0.35, f"copy_dummy_acc={copy_dummy_acc:.4f} >= 0.35 — copy shortcut not blocked!"
    assert majority_acc < 0.35, f"majority_dummy_acc={majority_acc:.4f} >= 0.35 — majority shortcut not blocked!"

    return_rows = [r for r in transcript if r["is_return_phase"]]
    novel_shift_rows = [r for r in transcript if s1 <= r["t"] < s3]
    mean_repair = sum(r["repair_latency_steps"] for r in shift_repairs) / max(1, len(shift_repairs))
    mean_post_fb_repair = sum(r["post_feedback_repair_latency_steps"] for r in shift_repairs) / max(1, len(shift_repairs))

    return {
        "schema": "hyperion-x17-opaque-continuous-env",
        "n_steps": n_steps,
        "delay_steps": delay,
        "shift_steps": list(shift_steps),
        "true_exact_return_regime0_at_phase3": True,
        "contains_lexical_cues": False,
        "model_acc": round(model_acc, 4),
        "copy_dummy_acc": round(copy_dummy_acc, 4),
        "copy_last_dummy_acc": round(copy_last_acc, 4),
        "copy_query_dummy_acc": round(copy_query_acc, 4),
        "copy_last_src_dummy_acc": round(copy_last_src_acc, 4),
        "majority_dummy_acc": round(majority_acc, 4),
        "bayesian_oracle_acc": round(oracle_acc, 4),
        "copy_dummy_blocked": copy_dummy_acc < 0.35,
        "majority_dummy_blocked": majority_acc < 0.35,
        "mean_repair_latency_steps": round(mean_repair, 3),
        "mean_post_feedback_repair_latency_steps": round(mean_post_fb_repair, 3),
        "shift_repairs": shift_repairs,
        "return_regime_acc": round(sum(int(r["correct"]) for r in return_rows) / max(1, len(return_rows)), 4),
        "novel_shift_acc": round(sum(int(r["correct"]) for r in novel_shift_rows) / max(1, len(novel_shift_rows)), 4),
        "state_carry_used": ever_used_carry,
        "transcript_sample": transcript[:8],
    }


# ---------------------------------------------------------------------------
# D. Closed-Loop Active Experiment Design / VOI Oracle Benchmark
# ---------------------------------------------------------------------------

VOI_RULES: tuple[str, ...] = tuple(f"h_{i}" for i in range(8))
VOI_PROBES: tuple[str, ...] = ("q_0", "q_1", "q_2", "q_3")

# 8 mutually distinguishable hidden rules x 4 probe outcomes:
#   q_0, q_1, q_2 form an orthogonal 3-bit code (1.0 bit EIG each -> 3.0 queries optimal),
#   q_3 is a low-EIG unbalanced probe (1 only for h_7 -> 0.5436 bits initially, 0 once h_7 ruled out).
_VOI_OUTCOME_TABLE: tuple[tuple[int, int, int, int], ...] = tuple(
    (h & 1, (h >> 1) & 1, (h >> 2) & 1, 1 if h == 7 else 0) for h in range(8)
)
assert len(set(_VOI_OUTCOME_TABLE)) == 8, "All 8 hidden VOI rules must be mutually distinguishable"


def _posterior_entropy_bits(consistent: Sequence[int]) -> float:
    n = len(consistent)
    return math.log2(float(n)) if n > 1 else 0.0


def _expected_info_gain_bits(consistent: Sequence[int], q_idx: int) -> float:
    """Exact BALAH Expected Information Gain EIG(q; P) = H(P) - E_o[H(P | q, o)]."""
    n = len(consistent)
    if n <= 1:
        return 0.0
    buckets: dict[int, list[int]] = defaultdict(list)
    for h in consistent:
        buckets[_VOI_OUTCOME_TABLE[h][q_idx]].append(h)
    h_before = math.log2(float(n))
    h_after = sum((len(b) / float(n)) * _posterior_entropy_bits(b) for b in buckets.values())
    return h_before - h_after


def _voi_efficiency_ratio(solve_acc: float, mean_queries: float, oracle_queries: float) -> float:
    """Chance-adjusted information efficiency relative to the theoretical BALAH EIG oracle.
    Random guessing (`solve_acc <= 1/8`) yields 0.0; exact oracle yields 1.0."""
    norm_acc = max(0.0, (solve_acc - 0.125) / 0.875)
    q_eff = oracle_queries / max(1.0, mean_queries)
    return round(min(1.5, norm_acc * q_eff), 5)


def run_active_voi_benchmark(
    model: nn.Module,
    device: torch.device | str,
    n_trials: int = 24,
    *,
    seed: int = 17900,
    max_queries: int = 6,
) -> dict[str, Any]:
    """Closed-loop active experiment design / VOI oracle benchmark over 8 hidden rules `h_0..h_7`
    and 4 candidate probe queries `q_0..q_3` (plus `ANSWER`).

    Compares:
      1. `neural_model`: uses `voi_logits` (ANSWER vs QUERY gating) + next-token candidate scoring,
         carrying `init_state` / `init_hyp` across turns when supported.
      2. `random_query`: uniform random query selection with identical Bayesian posterior stopping.
      3. `entropy_greedy_oracle`: exact BALAH Expected Information Gain (`argmax EIG(q)`).
    """
    dev = torch.device(device)
    rng = random.Random(seed)
    # Balanced schedule across all 8 hidden rules
    hidden_rules = [i % 8 for i in range(n_trials)]
    rng.shuffle(hidden_rules)

    # 1. Entropy-Greedy BALAH Oracle
    oracle_q_list: list[int] = []
    oracle_hits = 0
    for h_true in hidden_rules:
        consistent = list(range(8))
        q_used = 0
        while len(consistent) > 1 and q_used < max_queries:
            best_q = max(range(4), key=lambda qi: (_expected_info_gain_bits(consistent, qi), -qi))
            out = _VOI_OUTCOME_TABLE[h_true][best_q]
            consistent = [h for h in consistent if _VOI_OUTCOME_TABLE[h][best_q] == out]
            q_used += 1
        pred_h = consistent[0]
        oracle_hits += int(pred_h == h_true)
        oracle_q_list.append(q_used)
    oracle_acc = oracle_hits / max(1, n_trials)
    oracle_mean_q = sum(oracle_q_list) / max(1, n_trials)

    # 2. Random-Query Baseline (uniform over q_0..q_3 each step, fair Bayesian decoder)
    rand_rng = random.Random(seed + 101)
    rand_q_list: list[int] = []
    rand_hits = 0
    for h_true in hidden_rules:
        consistent = list(range(8))
        q_used = 0
        while len(consistent) > 1 and q_used < max_queries:
            qi = rand_rng.randrange(4)
            out = _VOI_OUTCOME_TABLE[h_true][qi]
            consistent = [h for h in consistent if _VOI_OUTCOME_TABLE[h][qi] == out]
            q_used += 1
        pred_h = rand_rng.choice(consistent)
        rand_hits += int(pred_h == h_true)
        rand_q_list.append(q_used)
    rand_acc = rand_hits / max(1, n_trials)
    rand_mean_q = sum(rand_q_list) / max(1, n_trials)

    # 2b. Random-No-Repeat diagnostic baseline (sampling without replacement from unasked probes)
    rnr_rng = random.Random(seed + 202)
    rnr_q_list: list[int] = []
    rnr_hits = 0
    for h_true in hidden_rules:
        consistent = list(range(8))
        avail = [0, 1, 2, 3]
        q_used = 0
        while len(consistent) > 1 and avail and q_used < max_queries:
            qi = rnr_rng.choice(avail)
            avail.remove(qi)
            out = _VOI_OUTCOME_TABLE[h_true][qi]
            consistent = [h for h in consistent if _VOI_OUTCOME_TABLE[h][qi] == out]
            q_used += 1
        pred_h = rnr_rng.choice(consistent)
        rnr_hits += int(pred_h == h_true)
        rnr_q_list.append(q_used)
    rnr_acc = rnr_hits / max(1, n_trials)
    rnr_mean_q = sum(rnr_q_list) / max(1, n_trials)

    # 3. Neural Model Policy (voi_logits gating + candidate log-prob scoring + state carry)
    model.eval()
    neural_q_list: list[int] = []
    neural_hits = 0
    neural_bayes_hits = 0
    neural_repeated_q = 0
    neural_total_q = 0
    used_voi_head = False
    actions_cands = list(VOI_PROBES) + ["ANSWER"]

    for h_true in hidden_rules:
        obs_hist: list[tuple[str, int]] = []
        asked_set: set[int] = set()
        consistent = list(range(8))
        carry: dict[str, torch.Tensor] = {}
        q_used = 0

        for _ in range(max_queries):
            obs_s = ", ".join(f"{qn}={ov}" for qn, ov in obs_hist)
            prompt = f"voi_exp: obs=[{obs_s}]; act?"
            cand_scores, pref_meta = _score_candidates_x17(model, prompt, actions_cands, dev, carry_state=carry)
            new_carry = _extract_carry_state(pref_meta)
            if new_carry:
                carry = new_carry

            # Fuse `voi_logits` (ANSWER=0, QUERY=2) cleanly into action scores when exposed
            voi_lg = pref_meta.get("voi_logits")
            if isinstance(voi_lg, torch.Tensor) and voi_lg.size(-1) >= 3:
                used_voi_head = True
                vp = F.softmax(voi_lg[0, -1, :].float(), dim=-1)
                log_ans = math.log(max(1e-6, float(vp[0].item())))
                log_qry = math.log(max(1e-6, float(vp[2].item())))
                cand_scores["ANSWER"] += log_ans
                for qn in VOI_PROBES:
                    cand_scores[qn] += log_qry

            chosen = max(actions_cands, key=lambda a: cand_scores[a])
            if chosen == "ANSWER":
                break
            qi = VOI_PROBES.index(chosen)
            if qi in asked_set:
                neural_repeated_q += 1
            asked_set.add(qi)
            neural_total_q += 1
            out = _VOI_OUTCOME_TABLE[h_true][qi]
            obs_hist.append((chosen, out))
            consistent = [h for h in consistent if _VOI_OUTCOME_TABLE[h][qi] == out]
            q_used += 1

        # Final rule identification via candidate log-prob scoring over h_0..h_7
        obs_s = ", ".join(f"{qn}={ov}" for qn, ov in obs_hist)
        rule_prompt = f"voi_exp: obs=[{obs_s}]; rule?"
        rule_scores, _ = _score_candidates_x17(model, rule_prompt, VOI_RULES, dev, carry_state=carry)
        pred_rule = max(VOI_RULES, key=lambda r: rule_scores[r])
        neural_hits += int(VOI_RULES.index(pred_rule) == h_true)
        # Also measure exact information quality of the model's chosen queries under a Bayes decoder
        neural_bayes_hits += int(h_true in consistent) / max(1, len(consistent))
        neural_q_list.append(q_used)

    neural_acc = neural_hits / max(1, n_trials)
    neural_mean_q = sum(neural_q_list) / max(1, n_trials)
    neural_bayes_acc = neural_bayes_hits / max(1, n_trials)

    oracle_eff = _voi_efficiency_ratio(oracle_acc, oracle_mean_q, oracle_mean_q)
    rand_eff = _voi_efficiency_ratio(rand_acc, rand_mean_q, oracle_mean_q)
    rnr_eff = _voi_efficiency_ratio(rnr_acc, rnr_mean_q, oracle_mean_q)
    neural_eff = _voi_efficiency_ratio(neural_acc, neural_mean_q, oracle_mean_q)

    return {
        "schema": "hyperion-x17-active-voi-benchmark",
        "n_trials": n_trials,
        "n_rules": len(VOI_RULES),
        "n_probes": len(VOI_PROBES),
        "max_queries": max_queries,
        "all_rules_mutually_distinguishable": True,
        "used_voi_logits_head": used_voi_head,
        "neural_model": {
            "mean_queries_to_solve": round(neural_mean_q, 4),
            "solve_acc": round(neural_acc, 4),
            "voi_efficiency_ratio": neural_eff,
            "query_info_bayes_decoder_acc": round(neural_bayes_acc, 4),
            "repeated_query_rate": round(neural_repeated_q / max(1, neural_total_q), 4),
        },
        "random_query": {
            "mean_queries_to_solve": round(rand_mean_q, 4),
            "solve_acc": round(rand_acc, 4),
            "voi_efficiency_ratio": rand_eff,
        },
        "random_no_repeat_diag": {
            "mean_queries_to_solve": round(rnr_mean_q, 4),
            "solve_acc": round(rnr_acc, 4),
            "voi_efficiency_ratio": rnr_eff,
        },
        "entropy_greedy_oracle": {
            "mean_queries_to_solve": round(oracle_mean_q, 4),
            "solve_acc": round(oracle_acc, 4),
            "voi_efficiency_ratio": oracle_eff,
        },
        "oracle_beats_random": bool(
            oracle_eff > rand_eff and oracle_mean_q < rand_mean_q and oracle_acc >= rand_acc
        ),
    }


# ---------------------------------------------------------------------------
# E. Grounded Real-Text UTF-8 bpb + Permanently Sealed Blind Confirmation (D_SEALED)
# ---------------------------------------------------------------------------


def eval_real_text_bpb(
    model: nn.Module,
    device: torch.device | str,
    repo_root: Path | str | None = None,
    *,
    seq_len: int = 128,
    order: int = 3,
) -> dict[str, Any]:
    """Document-level split real-text UTF-8 bits-per-byte (`bpb`) vs smoothed byte-3gram baseline."""
    dev = torch.device(device)
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    tr_b, va_b, te_b, prov = _build_real_text_corpus(root)
    if not te_b:
        raise FileNotFoundError(f"Could not locate real-text test corpus under repo_root={root}")

    ngram_bpb = _byte_ngram_bpb(tr_b, te_b, order=order)
    eff_seq = min(int(seq_len), max(16, int(getattr(model, "max_seq", 128)) - 1))
    model.eval()
    n_win = min(12, max(0, (len(te_b) - 1) // eff_seq))
    tot_nll = 0.0
    tot_bytes = 0
    with torch.inference_mode():
        for w in range(n_win):
            chunk = list(te_b[w * eff_seq : (w + 1) * eff_seq + 1])
            x = torch.tensor([chunk[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor([chunk[1:]], dtype=torch.long, device=dev)
            meta, _ = _model_forward_meta(model, x, doc_ids=torch.zeros_like(x))
            lg = meta["logits"].float()
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum")
            tot_nll += float(loss.item())
            tot_bytes += int(y.numel())
    neural_bpb = round((tot_nll / max(1, tot_bytes)) / math.log(2.0), 4) if tot_bytes > 0 else 8.0

    try:
        te_b.decode("utf-8", errors="strict")
        valid_utf8 = True
    except UnicodeDecodeError:
        valid_utf8 = False

    return {
        "schema": "hyperion-x17-real-text-bpb",
        "ngram_order": order,
        "byte_ngram_order3_bpb": ngram_bpb,
        "neural_bpb": neural_bpb,
        "bpb_gap_vs_ngram": round(neural_bpb - ngram_bpb, 4),
        "beats_byte_3gram": bool(neural_bpb < ngram_bpb),
        "test_bytes_evaluated": tot_bytes,
        "valid_utf8_corpus": valid_utf8,
        "real_text_provenance_sha256": prov,
    }


def make_hyperion_sealed_cases(
    *,
    n_episodes: int = 64,
    seed: int = 991717,
    exclude_raw_hashes: set[str] | frozenset[str] = frozenset(),
) -> list[EpisodeSpec]:
    """Permanently sealed blind confirmation generator (`D_SEALED`) using unseen prime modulus 29,
    unseen symbol alphabet (`za..zh`), and zero split/shortcut tags."""
    mod = 29
    rng = random.Random(seed)
    seen: set[str] = set(exclude_raw_hashes)
    out: list[EpisodeSpec] = []
    tries = 0

    while len(out) < n_episodes and tries < n_episodes * 40:
        tries += 1
        idx = len(out)
        wid = f"D_SEALED_w{idx:05d}"
        fam = idx % 5
        if fam == 0:
            ep = _make_s1_register_episode(
                rng, wid, "D_SEALED", rule_prefix="sealed_reg", mod=mod, regs=_REG_SEALED
            )
        elif fam == 1:
            ep = _make_s4_cond_cf_episode(rng, wid, "D_SEALED", mod=mod, regs=_REG_SEALED)
        elif fam == 2:
            ep = _make_s6_belief_revision_episode(
                rng, wid, "D_SEALED", mod=mod, keys=_REG_SEALED[:4], srcs=("s0", "s1", "s2", "s3")
            )
        elif fam == 3:
            ep = _make_s7_3var_relational_episode(rng, wid, "D_SEALED", mod=mod, regs=_REG_SEALED)
        else:
            ep = _make_s8_compositional_episode(rng, wid, "D_SEALED", mod=mod, regs=_REG_SEALED)

        h = raw_bytes_sha256(ep.prompt)
        if h in seen:
            continue
        seen.add(h)
        out.append(ep)

    if len(out) < n_episodes:
        raise RuntimeError(f"Could only generate {len(out)}/{n_episodes} unique D_SEALED episodes")
    return out


__all__ = [
    "VOCAB_SIZE",
    "PAD",
    "BOS",
    "EOS",
    "SEP",
    "STAGES_8",
    "DEPTH_GEN_ALL",
    "DEPTH_GEN_TRAIN",
    "DEPTH_GEN_EVAL",
    "VOI_RULES",
    "VOI_PROBES",
    "EpisodeSpec",
    "IntactPackedShard",
    "encode_utf8_bytes",
    "decode_utf8_strict",
    "build_intact_shard",
    "eval_4way_contract",
    "raw_bytes_sha256",
    "canonical_structure_sha256",
    "audit_split_against_exposure",
    "build_hyperion_stage_episodes",
    "build_8stage_shards",
    "collect_episode_correctness",
    "eval_per_example_forgetting",
    "build_depth_gen_suite",
    "eval_depth_gen_suite",
    "run_hyperion_continuous_env",
    "run_active_voi_benchmark",
    "eval_real_text_bpb",
    "make_hyperion_sealed_cases",
]
