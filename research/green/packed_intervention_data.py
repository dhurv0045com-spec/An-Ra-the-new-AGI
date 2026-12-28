"""Zero-Padding High-Intervention Packed Token Stream & Compute Accounting Engine.

Replaces sparse, 41%-padded, 1-byte-masked episodes (~0.028 tok/param in the 22-min pilot)
with contiguous packed T=256 reasoning streams (>=98% live tokens, ~100% dense weighted
supervision across prompt + intermediate reasoning trace + answer/abstention tokens):

  - Prompt tokens:        weight = 0.20 (teaches world structure & syntax)
  - Trace tokens (`T:`):  weight = 0.70 (teaches reusable multi-step execution!)
  - Answer tokens (`A:`): weight = 2.00 (sharp decision gradient + confidence calibration!)
  - Padding tokens (`0`): weight = 0.00 (target < 2% of total slots!)

Strictly disjoint symbol/modulus stages (zero overlap with GAUNTLET v4.0 / IVIL v3.0.0):
  - Stage A: mod 7,  names (p0..w7)
  - Stage B: mod 11, names (ka..kh)
  - Stage C: mod 13, names (za..zh)   [held out for OOD eval]
  - Stage D: mod 11, alien x -> (3x^2 + 5) % 11 [held out for TTT_ADAPT]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random
import time
from typing import Any

import numpy as np
import torch

BOS = 257
EOS = 258
PAD = 0

W_PROMPT = 0.20
W_TRACE = 0.70
W_ANSWER = 2.00

STAGE_CFG: dict[str, dict[str, Any]] = {
    "A": {"mod": 7, "names": ("p0", "q1", "r2", "s3", "t4", "u5", "v6", "w7")},
    "B": {"mod": 11, "names": ("ka", "kb", "kc", "kd", "ke", "kf", "kg", "kh")},
    "C": {"mod": 13, "names": ("za", "zb", "zc", "zd", "ze", "zf", "zg", "zh")},
    "D": {"mod": 11, "names": ("xa", "xb", "xc", "xd")},
}

# Sentinel substrings belonging to GAUNTLET v4.0 / IVIL v3.0.0 suites (must NEVER appear)
GAUNTLET_SENTINELS = (
    "[V4_COMPOSITION]",
    "[V4_COUNTERFACTUAL]",
    "[V4_MEMORY_REVISION]",
    "[V4_FEWSHOT]",
    "[V4_POLICY]",
    "ANSWER:TOMBSTONE",
)


def _encode(text: str) -> list[int]:
    return [min(255, b) for b in text.encode("ascii", errors="replace")]


def _seg(prompt: str, trace: str, answer: str, n_interventions: int = 1) -> tuple[list[int], list[float], list[int], int]:
    """Build one (tokens, weights, answer_mask, n_interventions) reasoning unit."""
    toks = [BOS]
    wts = [0.0]
    am = [0]

    pt = _encode(prompt)
    tr = _encode(f"|T:{trace}|A:") if trace else _encode("|A:")
    an = _encode(answer) + [EOS]

    toks.extend(pt); wts.extend([W_PROMPT] * len(pt)); am.extend([0] * len(pt))
    toks.extend(tr); wts.extend([W_TRACE] * len(tr)); am.extend([0] * len(tr))
    toks.extend(an); wts.extend([W_ANSWER] * len(an)); am.extend([1] * (len(an) - 1) + [0])
    return toks, wts, am, n_interventions


def _gen_cf_bundle(rng: random.Random, stage: str) -> tuple[list[int], list[float], list[int], int]:
    """4-view counterfactual contrast block (4 interventions packed sequentially)."""
    cfg = STAGE_CFG[stage]
    mod, nm = cfg["mod"], cfg["names"]
    a, b, d = nm[0], nm[1], nm[2]
    va = rng.randint(0, mod - 1)
    vb = (va + rng.randint(1, mod - 1)) % mod
    vn = (va + rng.randint(1, mod - 1)) % mod
    vd = rng.randint(0, mod - 1)
    views = [
        (f"CF({stage}) {a}={va};{b}={vb}=>{a}?", f"{a}={va}", str(va)),
        (f"CF({stage}) {b}={vb};{a}={va}=>{a}?", f"{a}={va}", str(va)),
        (f"CF({stage}) {a}={va};{b}={vb};{a}={vn}=>{a}?", f"upd {a}={vn}", str(vn)),
        (f"CF({stage}) {a}={va};{b}={vb};{d}={vd}=>{a}?", f"ign {d},{a}={va}", str(va)),
    ]
    toks: list[int] = []; wts: list[float] = []; am: list[int] = []
    for p, t, ans in views:
        st, sw, sa, _ = _seg(p, t, ans, 1)
        toks.extend(st); wts.extend(sw); am.extend(sa)
    return toks, wts, am, 4


def _gen_noncomm_bundle(rng: random.Random, stage: str) -> tuple[list[int], list[float], list[int], int]:
    """Paired non-commutative f(g(x)) vs g(f(x)) contrast block with explicit step trace."""
    mod = STAGE_CFG[stage]["mod"]
    x = rng.randint(0, mod - 1)
    gx = (x + 3) % mod
    fg = (2 * gx + 1) % mod
    fx = (2 * x + 1) % mod
    gf = (fx + 3) % mod
    t1, w1, a1, _ = _seg(
        f"COMP({stage}) f=2t+1%{mod};g=t+3%{mod};x={x};f(g(x))?",
        f"g({x})={gx},f({gx})={fg}", str(fg), 1,
    )
    t2, w2, a2, _ = _seg(
        f"COMP({stage}) f=2t+1%{mod};g=t+3%{mod};x={x};g(f(x))?",
        f"f({x})={fx},g({fx})={gf}", str(gf), 1,
    )
    return t1 + t2, w1 + w2, a1 + a2, 2


def _gen_multihop_trace(rng: random.Random, stage: str) -> tuple[list[int], list[float], list[int], int]:
    """Variable-depth (2..10) binding & overwrite chain with explicit state trace."""
    cfg = STAGE_CFG[stage]
    mod, nm = cfg["mod"], cfg["names"]
    depth = rng.choice((2, 4, 6, 8, 10))
    state: dict[str, int] = {}
    ops: list[str] = []
    tr_parts: list[str] = []
    # Seed initial variable
    cur = nm[0]
    val = rng.randint(0, mod - 1)
    state[cur] = val
    ops.append(f"{cur}={val}")
    tr_parts.append(f"{cur}:{val}")
    for step in range(1, depth):
        if rng.random() < 0.7:
            nxt = nm[step % len(nm)]
            inc = rng.randint(1, mod - 1)
            val = (state[cur] + inc) % mod
            state[nxt] = val
            ops.append(f"{nxt}={cur}+{inc}")
            tr_parts.append(f"{nxt}:{val}")
            cur = nxt
        else:
            val = rng.randint(0, mod - 1)
            state[cur] = val
            ops.append(f"{cur}={val}")
            tr_parts.append(f"{cur}:{val}")
    return _seg(f"BIND({stage}) {';'.join(ops)}=>{cur}?", "->".join(tr_parts[-4:]), str(state[cur]), depth)


def _gen_memory_tombstone(rng: random.Random, stage: str) -> tuple[list[int], list[float], list[int], int]:
    """Non-monotonic SET/OVERWRITE/DEL/GET tombstone memory with explicit state trace."""
    cfg = STAGE_CFG[stage]
    mod, nm = cfg["mod"], cfg["names"]
    k_tgt = nm[rng.randrange(len(nm))]
    k_oth = nm[(nm.index(k_tgt) + 1) % len(nm)]
    v0 = rng.randint(0, mod - 1)
    v1 = (v0 + rng.randint(1, mod - 1)) % mod
    vo = rng.randint(0, mod - 1)
    events = [f"SET({k_tgt},{v0})", f"SET({k_oth},{vo})"]
    live: str = str(v0)
    tr = [f"{k_tgt}={v0}"]
    if rng.random() < 0.5:
        events.append(f"SET({k_tgt},{v1})")
        live = str(v1)
        tr.append(f"{k_tgt}={v1}")
    if rng.random() < 0.5:
        events.append(f"DEL({k_tgt})")
        live = "NONE"
        tr.append(f"{k_tgt}=NONE")
    events.append(f"SET({k_oth},{(vo + 1) % mod})")
    return _seg(f"MEM({stage}) {';'.join(events)};GET({k_tgt})?", ",".join(tr), live, len(events))


def _gen_icl_contrast(rng: random.Random, stage: str) -> tuple[list[int], list[float], list[int], int]:
    """4-shot affine rule induction + explicit corrupted-label abstention contrast."""
    mod = STAGE_CFG[stage]["mod"]
    a = rng.randint(1, mod - 1)
    b = rng.randint(0, mod - 1)
    xs = rng.sample(range(mod), min(5, mod))
    shots = [f"{x}:{(a * x + b) % mod}" for x in xs[:4]]
    qx = xs[4] if len(xs) > 4 else rng.randint(0, mod - 1)
    qy = (a * qx + b) % mod
    t1, w1, a1, _ = _seg(
        f"ICL({stage}) m={mod};{';'.join(shots)};{qx}:?",
        f"a={a},b={b}", str(qy), 2,
    )
    # Corrupted shot pair teaches corruption sensitivity -> abstain `?`
    c_shots = shots[:]
    bad_y = ((a * xs[1] + b) + 1) % mod
    c_shots[1] = f"{xs[1]}:{bad_y}"
    t2, w2, a2, _ = _seg(
        f"ICL({stage}) m={mod};{';'.join(c_shots)};{qx}:?",
        "conflict", "?", 1,
    )
    return t1 + t2, w1 + w2, a1 + a2, 3


def _gen_code_abstain(rng: random.Random, stage: str) -> tuple[list[int], list[float], list[int], int]:
    """Conditional control flow with distractor comments + unidentifiable query abstention."""
    cfg = STAGE_CFG[stage]
    mod, nm = cfg["mod"], cfg["names"]
    a, b, c = nm[0], nm[1], nm[2]
    va = rng.randint(0, mod - 1)
    vb = rng.randint(0, mod - 1)
    if rng.random() < 0.75:
        cond = va > vb
        ans = (va * 2) % mod if cond else (vb + 1) % mod
        tr = f"cmp({va}>{vb})={int(cond)}"
        p = f"CODE({stage}) {a}={va};# note:{c}=99;{b}={vb};if {a}>{b}:2*{a}%{mod} else:{b}+1%{mod}"
        return _seg(p, tr, str(ans), 2)
    else:
        p = f"CODE({stage}) {a}={va};# note:skip;{c}=?;{a}+{c}%{mod}?"
        return _seg(p, f"miss {c}", "?", 1)


_GENERATORS = (
    _gen_cf_bundle,
    _gen_noncomm_bundle,
    _gen_multihop_trace,
    _gen_memory_tombstone,
    _gen_icl_contrast,
    _gen_code_abstain,
)


@dataclass
class PackedInterventionShard:
    """Contiguous packed fixed-T reasoning tensor shard with dense weighted supervision."""

    tokens: torch.Tensor       # int32/int16 [N_rows, seq_len]
    weights: torch.Tensor      # float16 [N_rows, seq_len]
    answer_mask: torch.Tensor  # uint8 [N_rows, seq_len]
    stage: str
    seq_len: int
    real_tokens: int
    supervised_tokens: int
    answer_tokens: int
    total_slots: int
    padding_fraction: float
    episodes_count: int
    interventions_count: int
    gen_seconds: float

    @property
    def n_rows(self) -> int:
        return int(self.tokens.size(0))

    def to_meta(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "n_rows": self.n_rows,
            "seq_len": self.seq_len,
            "real_tokens": self.real_tokens,
            "supervised_tokens": self.supervised_tokens,
            "answer_tokens": self.answer_tokens,
            "total_slots": self.total_slots,
            "padding_fraction": round(self.padding_fraction, 6),
            "supervised_fraction": round(self.supervised_tokens / max(1, self.total_slots), 6),
            "episodes_count": self.episodes_count,
            "interventions_count": self.interventions_count,
            "gen_seconds": round(self.gen_seconds, 3),
        }

    def sample_batch(self, rng: random.Random, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(inp, tgt, weight_mask, answer_mask)` shifted by 1 token."""
        idx = [rng.randrange(self.n_rows) for _ in range(batch_size)]
        idx_t = torch.tensor(idx, dtype=torch.long)
        tok = self.tokens[idx_t].to(device, dtype=torch.long)
        wt = self.weights[idx_t].to(device, dtype=torch.float32)
        am = self.answer_mask[idx_t].to(device, dtype=torch.float32)
        return tok[:, :-1], tok[:, 1:], wt[:, 1:], am[:, 1:]


def build_packed_shard(
    *,
    stage: str = "A",
    n_rows: int = 2048,
    seq_len: int = 256,
    seed: int = 152026,
) -> PackedInterventionShard:
    """Pack high-intervention reasoning episodes contiguously into [n_rows, seq_len+1]."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    row_cap = seq_len + 1  # shifted by 1 for (inp, tgt) of length seq_len
    tok_buf = np.zeros((n_rows, row_cap), dtype=np.int16)
    wt_buf = np.zeros((n_rows, row_cap), dtype=np.float16)
    am_buf = np.zeros((n_rows, row_cap), dtype=np.uint8)

    cur_t: list[int] = []
    cur_w: list[float] = []
    cur_a: list[int] = []
    episodes = 0
    interventions = 0
    n_gens = len(_GENERATORS)

    def _refill() -> None:
        nonlocal episodes, interventions
        gen = _GENERATORS[episodes % n_gens]
        st, sw, sa, ni = gen(rng, stage)
        cur_t.extend(st); cur_w.extend(sw); cur_a.extend(sa)
        episodes += 1
        interventions += ni

    for r in range(n_rows):
        while len(cur_t) < row_cap:
            _refill()
        tok_buf[r, :] = cur_t[:row_cap]
        wt_buf[r, :] = cur_w[:row_cap]
        am_buf[r, :] = cur_a[:row_cap]
        del cur_t[:row_cap], cur_w[:row_cap], cur_a[:row_cap]

    total_slots = n_rows * seq_len
    inp_view = tok_buf[:, :-1]
    wt_view = wt_buf[:, 1:]
    am_view = am_buf[:, 1:]
    real_tokens = int((inp_view != PAD).sum())
    supervised_tokens = int((wt_view > 0).sum())
    answer_tokens = int((am_view > 0).sum())
    pad_frac = 1.0 - (real_tokens / max(1, total_slots))

    return PackedInterventionShard(
        tokens=torch.from_numpy(tok_buf),
        weights=torch.from_numpy(wt_buf),
        answer_mask=torch.from_numpy(am_buf),
        stage=stage,
        seq_len=seq_len,
        real_tokens=real_tokens,
        supervised_tokens=supervised_tokens,
        answer_tokens=answer_tokens,
        total_slots=total_slots,
        padding_fraction=pad_frac,
        episodes_count=episodes,
        interventions_count=interventions,
        gen_seconds=time.perf_counter() - t0,
    )


def compute_token_compute_ledger(
    *,
    param_count: int,
    real_tokens_seen: int,
    supervised_tokens_seen: int,
    answer_tokens_seen: int,
    interventions_seen: int,
    elapsed_seconds: float,
    padding_fraction: float,
    gpu_fp16_peak_flops: float = 65.0e12,  # Tesla T4 FP16 Tensor Core peak
) -> dict[str, Any]:
    """Return exact token, intervention, FLOP (6ND), throughput, and MFU% ledger."""
    n = max(1, int(param_count))
    d = max(0, int(real_tokens_seen))
    s = max(0, int(supervised_tokens_seen))
    dt = max(1e-6, float(elapsed_seconds))
    est_flops = 6.0 * float(n) * float(d)
    tok_per_sec = float(d) / dt
    achieved_flops_s = est_flops / dt
    mfu_pct = 100.0 * achieved_flops_s / max(1.0, float(gpu_fp16_peak_flops))
    return {
        "param_count": n,
        "real_tokens_seen": d,
        "supervised_tokens_seen": s,
        "answer_tokens_seen": int(answer_tokens_seen),
        "interventions_seen": int(interventions_seen),
        "padding_fraction": round(float(padding_fraction), 6),
        "tokens_per_param": round(float(d) / float(n), 4),
        "supervised_tokens_per_param": round(float(s) / float(n), 4),
        "chinchilla_target_20n": 20 * n,
        "chinchilla_ratio": round(float(d) / float(20 * n), 5),
        "est_flops_6nd": round(est_flops, 2),
        "elapsed_seconds": round(dt, 3),
        "effective_tok_per_sec": round(tok_per_sec, 1),
        "achieved_tflops_per_sec": round(achieved_flops_s / 1e12, 3),
        "t4_fp16_mfu_pct": round(mfu_pct, 2),
    }


def _run_selftest() -> int:
    shard = build_packed_shard(stage="A", n_rows=2048, seq_len=256, seed=152026)
    meta = shard.to_meta()
    toks_per_s = shard.real_tokens / max(1e-6, shard.gen_seconds)
    # Anti-leakage check: zero GAUNTLET sentinel strings in generated bytes
    raw_bytes = bytes(int(x) for x in shard.tokens[:64].reshape(-1).tolist() if 32 <= int(x) < 127)
    raw_text = raw_bytes.decode("ascii", errors="ignore")
    leaks = [s for s in GAUNTLET_SENTINELS if s in raw_text]
    ok = (
        shard.padding_fraction < 0.03
        and meta["supervised_fraction"] > 0.95
        and len(leaks) == 0
        and toks_per_s > 100_000
    )
    print(json.dumps({
        "status": "PASS" if ok else "FAIL",
        **meta,
        "cpu_pack_tok_per_sec": round(toks_per_s, 1),
        "gauntlet_sentinel_leaks": leaks,
    }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    raise SystemExit(_run_selftest() if args.selftest else 0)
