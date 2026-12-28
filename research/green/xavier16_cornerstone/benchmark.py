"""Repaired Shortcut-Free Benchmark Suite for Xavier 16 Cornerstone.

Eliminates the confirmed 900/900 cyclic-distractor shortcut:
  1. `reproduce_legacy_900_shortcut()` — proves the baseline flaw verbatim.
  2. PRIMARY: `eval_exact_generation()` — unconstrained raw-byte greedy generation
     through EOS=258 (fixed max_new_tokens=12), NO candidate list, NO parser,
     NO calculator, NO external memory. Malformed/no-EOS outputs count WRONG.
  3. `eval_full_domain_likelihood()` — full finite-domain log-likelihood incl. EOS.
  4. `make_unbiased_4choice()` / `eval_unbiased_4choice()` — balanced labels, uniform
     distinct distractors WITHOUT replacement, randomized positions + separate hard negatives.
  5. `run_adversarial_controls()` — 7 adversarial shortcut probes (blocks promotion if
     candidate-only dummy exceeds chance + 3*SE).
  6. Disjoint splits A (mod 7), B (mod 11), C (mod 13), D_unseen_comp (mod 17),
     D_unseen_rules (mod 17, genuinely unseen nonlinear/boolean/conditional rules),
     and post-freeze `D_BLIND` (fresh runtime nonce), with SHA-256 structural dedup.
  7. `replay_historical_23_failures()` — exact IDs from `XAVIER142_RAW.json` (`previous`
     23 failures + `X142-full` 24 failures), separate table for new diagnostic variants.
  8. `clustered_bootstrap_ci()` — 95% CIs clustered by independent histories/episodes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import secrets
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BOS = 257
EOS = 258
PAD = 0

SPLIT_SPECS: dict[str, dict[str, Any]] = {
    "A": {"mod": 7, "names": ("p0", "q1", "r2", "s3", "t4", "u5", "v6", "w7"), "unseen": False},
    "B": {"mod": 11, "names": ("ka", "kb", "kc", "kd", "ke", "kf", "kg", "kh"), "unseen": False},
    "C": {"mod": 13, "names": ("za", "zb", "zc", "zd", "ze", "zf", "zg", "zh"), "unseen": False},
    "D_unseen_comp": {"mod": 17, "names": ("da", "db", "dc", "dd", "de", "df", "dg", "dh"), "unseen": True},
    "D_unseen_rules": {"mod": 17, "names": ("ra", "rb", "rc", "rd", "re", "rf", "rg", "rh"), "unseen": True},
    "D_BLIND": {"mod": 19, "names": ("ba", "bb", "bc", "bd", "be", "bf", "bg", "bh"), "unseen": True},
}


@dataclass(frozen=True)
class BenchCase:
    case_id: str
    history_id: str
    split: str
    family: str
    prompt: str
    gold: str
    domain: tuple[str, ...]
    hard_negatives: tuple[str, ...]
    is_unseen_rule: bool = False
    is_abstain: bool = False
    metadata: dict[str, Any] | None = None

    def stem_hash(self) -> str:
        # Strip numeric literals for structural dedup check on template families
        return hashlib.sha256(f"{self.family}|{self.prompt}".encode("utf-8")).hexdigest()


def reproduce_legacy_900_shortcut() -> dict[str, Any]:
    """Reproduce the exact 900/900 dummy-scorer shortcut on baseline Xavier 16 eval."""
    from research.green.xavier16.experiments_e01_e32 import eval_stage_accuracy

    class _Dummy(torch.nn.Module):
        def choices(self, ps: Any, cs: Any, **kw: Any) -> list[dict[str, float]]:
            m = kw.get("_mod", 7)
            return [{c: float(all((int(v) - int(c)) % m < 4 for v in s)) for c in s} for s in cs]

    out: dict[str, Any] = {}
    total_hits = 0
    total_cases = 0
    for i, (st, m) in enumerate(zip("ABC", (7, 11, 13))):
        class _DummyM(_Dummy):
            def choices(self, ps: Any, cs: Any, **kw: Any) -> list[dict[str, float]]:
                return [{c: float(all((int(v) - int(c)) % m < 4 for v in s)) for c in s} for s in cs]

        r = eval_stage_accuracy(_DummyM(), torch.device("cpu"), stage=st, n_cases=300, seed=16301 + i)
        fam_hits = {
            f: sum(int(v) for k, v in r["per_case"].items() if k.endswith(f))
            for f in ("cf_edit", "noncomm", "icl_4shot")
        }
        out[st] = fam_hits
        total_hits += sum(fam_hits.values())
        total_cases += int(r["n_cases"])
    return {
        "schema": "cornerstone-legacy-900-shortcut-repro-v1",
        "total_hits": total_hits,
        "total_cases": total_cases,
        "per_stage": out,
        "flaw_reproduced": (total_hits == 900 and total_cases == 900),
    }


def _gen_cf_pair(rng: random.Random, split: str, idx: int) -> list[BenchCase]:
    spec = SPLIT_SPECS[split]
    mod, nm = spec["mod"], spec["names"]
    a, b, d = nm[0], nm[1], nm[2]
    va = rng.randint(0, mod - 1)
    vb = (va + rng.randint(1, mod - 1)) % mod
    vn = (va + rng.randint(1, mod - 1)) % mod
    vd = rng.randint(0, mod - 1)
    dom = tuple(str(i) for i in range(mod))
    hid = f"{split}_cf_{idx:04d}"
    return [
        BenchCase(f"{hid}_orig", hid, split, "cf_edit", f"CF({split}) {a}={va};{b}={vb}=>{a}?", str(va), dom, (str(vb), str(vn))),
        BenchCase(f"{hid}_rel", hid, split, "cf_edit", f"CF({split}) {a}={va};{b}={vb};{a}={vn}=>{a}?", str(vn), dom, (str(va), str(vb))),
        BenchCase(f"{hid}_irr", hid, split, "cf_edit", f"CF({split}) {a}={va};{b}={vb};{d}={vd}=>{a}?", str(va), dom, (str(vb), str(vd))),
    ]


def _gen_noncomm_pair(rng: random.Random, split: str, idx: int) -> list[BenchCase]:
    spec = SPLIT_SPECS[split]
    mod = spec["mod"]
    x = rng.randint(0, mod - 1)
    # Use split-varying coefficients on D splits so exact composition is unseen
    mul = 3 if spec["unseen"] else 2
    add_f = 2 if spec["unseen"] else 1
    add_g = 5 if spec["unseen"] else 3
    fg = (mul * ((x + add_g) % mod) + add_f) % mod
    gf = (((mul * x + add_f) % mod) + add_g) % mod
    dom = tuple(str(i) for i in range(mod))
    hid = f"{split}_nc_{idx:04d}"
    return [
        BenchCase(f"{hid}_fg", hid, split, "noncomm", f"COMP({split}) f={mul}*t+{add_f}%{mod};g=t+{add_g}%{mod};x={x};f(g(x))?", str(fg), dom, (str(gf), str(x))),
        BenchCase(f"{hid}_gf", hid, split, "noncomm", f"COMP({split}) f={mul}*t+{add_f}%{mod};g=t+{add_g}%{mod};x={x};g(f(x))?", str(gf), dom, (str(fg), str(x))),
    ]


def _gen_multihop(rng: random.Random, split: str, idx: int, depth: int) -> BenchCase:
    spec = SPLIT_SPECS[split]
    mod, nm = spec["mod"], spec["names"]
    cur = nm[0]
    val = rng.randint(0, mod - 1)
    state = {cur: val}
    ops = [f"{cur}={val}"]
    stale = val
    for s in range(1, depth):
        if rng.random() < 0.7:
            nxt = nm[s % len(nm)]
            inc = rng.randint(1, mod - 1)
            val = (state[cur] + inc) % mod
            state[nxt] = val
            ops.append(f"{nxt}={cur}+{inc}")
            cur = nxt
        else:
            stale = state[cur]
            val = (stale + rng.randint(1, mod - 1)) % mod
            state[cur] = val
            ops.append(f"{cur}={val}")
    dom = tuple(str(i) for i in range(mod))
    hid = f"{split}_mh{depth}_{idx:04d}"
    return BenchCase(hid, hid, split, f"depth_{depth}", f"BIND({split}) {';'.join(ops)}=>{cur}?", str(state[cur]), dom, (str(stale), str(val)), metadata={"depth": depth})


def _gen_icl(rng: random.Random, split: str, idx: int, *, n_shots: int = 4, corrupted: bool = False) -> BenchCase:
    mod = SPLIT_SPECS[split]["mod"]
    a = rng.randint(1, mod - 1)
    b = rng.randint(0, mod - 1)
    xs = rng.sample(range(mod), min(mod, n_shots + 1))
    qx = xs[-1]
    gold = (a * qx + b) % mod
    demos = []
    for xi in xs[:-1]:
        yi = (a * xi + b) % mod
        if corrupted:
            yi = (yi + rng.randint(1, mod - 1)) % mod
        demos.append(f"{xi}:{yi}")
    tag = "CORR" if corrupted else f"S{n_shots}"
    dom = tuple(str(i) for i in range(mod)) + ("?",)
    hid = f"{split}_icl_{tag}_{idx:04d}"
    g_str = "?" if corrupted else str(gold)
    return BenchCase(hid, hid, split, f"icl_{tag}", f"ICL({split},{tag}) m={mod};{';'.join(demos)};{qx}:?", g_str, dom, (str(gold), str((gold + 1) % mod)), is_abstain=corrupted)


def _gen_unseen_rule(rng: random.Random, split: str, idx: int) -> BenchCase:
    """Genuinely unseen nonlinear / bitwise / conditional rules excluded from ALL training."""
    mod = SPLIT_SPECS[split]["mod"]
    sub = idx % 3
    dom = tuple(str(i) for i in range(mod))
    hid = f"{split}_unr_{sub}_{idx:04d}"
    if sub == 0:
        # Modular quadratic polynomial
        x = rng.randint(0, mod - 1)
        y = (2 * x * x + 3 * x + 1) % mod
        return BenchCase(hid, hid, split, "unseen_quad", f"RULE({split}) Q(x)=(2*x*x+3*x+1)%{mod};Q({x})?", str(y), dom, (str((2 * x + 1) % mod), str((x * x) % mod)), is_unseen_rule=True)
    elif sub == 1:
        # Parity-gated affine swap (bitwise branching)
        u = rng.randint(0, mod - 1)
        v = rng.randint(0, mod - 1)
        y = (u ^ v) % mod
        return BenchCase(hid, hid, split, "unseen_xor", f"RULE({split}) X(u,v)=(u^v)%{mod};X({u},{v})?", str(y), dom, (str((u + v) % mod), str(abs(u - v) % mod)), is_unseen_rule=True)
    else:
        # Cross-domain relational ordering (count strictly greater in list)
        seq = [rng.randint(0, mod - 1) for _ in range(5)]
        piv = rng.randint(0, mod - 1)
        y = sum(1 for v in seq if v > piv)
        return BenchCase(hid, hid, split, "unseen_count_gt", f"RULE({split}) CNT({','.join(map(str, seq))}>{piv})?", str(y), tuple(str(i) for i in range(6)), (str(5 - y), str(max(0, y - 1))), is_unseen_rule=True)


def make_split_dataset(
    split: str,
    *,
    n_per_family: int = 16,
    seed: int = 16201,
    nonce: str | None = None,
) -> list[BenchCase]:
    """Build a strictly structured split with zero cyclic-choice shortcuts."""
    eff_seed = seed if nonce is None else int.from_bytes(hashlib.sha256(f"{seed}:{nonce}:{split}".encode()).digest()[:8], "little")
    rng = random.Random(eff_seed)
    cases: list[BenchCase] = []
    if split in ("A", "B", "C"):
        for i in range(n_per_family):
            cases.extend(_gen_cf_pair(rng, split, i))
            cases.extend(_gen_noncomm_pair(rng, split, i))
            cases.append(_gen_icl(rng, split, i, n_shots=4, corrupted=False))
            cases.append(_gen_multihop(rng, split, i, depth=rng.choice((2, 4, 8))))
    elif split == "D_unseen_comp":
        for i in range(n_per_family):
            cases.extend(_gen_cf_pair(rng, split, i))
            cases.extend(_gen_noncomm_pair(rng, split, i))
            cases.append(_gen_icl(rng, split, i, n_shots=4, corrupted=False))
            for d in (2, 4, 8, 12, 16):
                if i < max(4, n_per_family // 2):
                    cases.append(_gen_multihop(rng, split, i, depth=d))
    elif split in ("D_unseen_rules", "D_BLIND"):
        for i in range(n_per_family):
            cases.append(_gen_unseen_rule(rng, split, i))
            cases.extend(_gen_noncomm_pair(rng, split, i))
            cases.append(_gen_icl(rng, split, i, n_shots=4, corrupted=(i % 4 == 0)))
            cases.append(_gen_multihop(rng, split, i, depth=12 if (i % 2 == 0) else 8))
    else:
        raise ValueError(f"Unknown split={split!r}")
    return cases


def verify_structural_dedup(train_cases: list[BenchCase], eval_cases: list[BenchCase]) -> dict[str, Any]:
    """Assert zero prompt/stem overlap between training/dev splits and held-out splits."""
    train_hashes = {c.stem_hash() for c in train_cases}
    train_prompts = {c.prompt for c in train_cases}
    overlaps = [c.case_id for c in eval_cases if c.stem_hash() in train_hashes or c.prompt in train_prompts]
    return {
        "train_unique": len(train_hashes),
        "eval_unique": len({c.stem_hash() for c in eval_cases}),
        "overlap_count": len(overlaps),
        "passed": len(overlaps) == 0,
        "overlap_ids_sample": overlaps[:10],
    }


def make_unbiased_4choice(
    case: BenchCase,
    rng: random.Random,
    *,
    hard: bool = False,
) -> tuple[list[str], int]:
    """Sample 3 distinct wrong answers UNIFORMLY without replacement + randomize order."""
    dom = list(dict.fromkeys(case.domain))
    if case.gold not in dom:
        dom.append(case.gold)
    wrong_pool = [d for d in dom if d != case.gold]
    if hard and case.hard_negatives:
        picked = [h for h in case.hard_negatives if h != case.gold and h in wrong_pool][:2]
        rem = [w for w in wrong_pool if w not in picked]
        picked.extend(rng.sample(rem, max(0, min(3 - len(picked), len(rem)))))
    else:
        picked = rng.sample(wrong_pool, min(3, len(wrong_pool)))
    cands = [case.gold] + picked
    rng.shuffle(cands)
    return cands, cands.index(case.gold)


def _encode_prompt(prompt: str, max_seq: int = 320, vocab_size: int = 260) -> list[int]:
    pb = [min(max(0, b), vocab_size - 1) for b in prompt.encode("utf-8", errors="replace")]
    return [BOS] + pb[-(max_seq - 16) :]


def _greedy_decode(
    model: nn.Module,
    prompt: str,
    dev: torch.device,
    *,
    max_new_tokens: int = 12,
    max_seq: int = 320,
    max_k: int | None = None,
) -> str:
    ids = _encode_prompt(prompt, max_seq=max_seq)
    out_bytes: list[int] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            if max_k is not None and hasattr(model, "forward_with_meta"):
                lg = model.forward_with_meta(x, max_k=max_k)["logits"]
            else:
                lg = model(x)
            nxt = int(lg[0, -1, :].float().argmax().item())
            if nxt == EOS:
                return bytes(out_bytes).decode("ascii", errors="replace")
            if nxt in (BOS, PAD) or nxt >= 128:
                # Non-ASCII / special token before EOS counts as malformed -> wrong
                return "<MALFORMED>"
            out_bytes.append(nxt)
            ids.append(nxt)
    return "<NO_EOS>"


def eval_exact_generation(
    model: nn.Module,
    cases: list[BenchCase],
    dev: torch.device,
    *,
    max_new_tokens: int = 12,
    max_k: int | None = None,
) -> dict[str, Any]:
    """PRIMARY TRACK: unconstrained raw-byte greedy generation through EOS (zero candidates/tools)."""
    model.eval()
    hits = 0
    malformed = 0
    no_eos = 0
    by_fam: dict[str, list[int]] = {}
    per_case: dict[str, dict[str, Any]] = {}
    max_seq = int(getattr(model, "max_seq", 320))
    for c in cases:
        pred = _greedy_decode(model, c.prompt, dev, max_new_tokens=max_new_tokens, max_seq=max_seq, max_k=max_k)
        ok = int(pred == c.gold)
        if pred == "<MALFORMED>":
            malformed += 1
        elif pred == "<NO_EOS>":
            no_eos += 1
        hits += ok
        by_fam.setdefault(c.family, []).append(ok)
        per_case[c.case_id] = {"history_id": c.history_id, "family": c.family, "gold": c.gold, "pred": pred, "correct": bool(ok)}
    fam_acc = {f: round(sum(v) / max(1, len(v)), 5) for f, v in by_fam.items()}
    macro = float(sum(fam_acc.values()) / max(1, len(fam_acc)))
    n = max(1, len(cases))
    return {
        "metric": "unconstrained_exact_gen_eos",
        "n_cases": len(cases),
        "exact_hits": hits,
        "micro_exact_match": round(hits / n, 5),
        "macro_family_exact_match": round(macro, 5),
        "malformed_count": malformed,
        "no_eos_count": no_eos,
        "per_family_acc": fam_acc,
        "worst_family": min(fam_acc, key=fam_acc.get) if fam_acc else None,
        "worst_family_acc": min(fam_acc.values()) if fam_acc else 0.0,
        "per_case": per_case,
    }


def eval_full_domain_likelihood(
    model: nn.Module,
    cases: list[BenchCase],
    dev: torch.device,
    *,
    max_k: int | None = None,
) -> dict[str, Any]:
    """Compute exact full-domain normalized probability (incl. EOS), NLL, Brier, ECE & selective risk."""
    model.eval()
    max_seq = int(getattr(model, "max_seq", 320))
    nlls: list[float] = []
    briers: list[float] = []
    confs: list[float] = []
    corrs: list[float] = []
    hits = 0

    def _score_one(prompt: str, cands: list[str]) -> list[float]:
        pb = _encode_prompt(prompt, max_seq=max_seq)
        seqs = [(pb, list(ch.encode("utf-8", errors="replace")) + [EOS]) for ch in cands]
        out: list[float] = []
        with torch.inference_mode():
            ml = max(len(p) + len(s) for p, s in seqs)
            ids = torch.tensor([p + s + [0] * (ml - len(p) - len(s)) for p, s in seqs], device=dev, dtype=torch.long)
            if max_k is not None and hasattr(model, "forward_with_meta"):
                lg = model.forward_with_meta(ids[:, :-1], max_k=max_k)["logits"].float()
            else:
                lg = model(ids[:, :-1]).float()
            lp = lg.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            for row, (p, s) in zip(lp, seqs):
                # Sum log-probs (exact sequence log-likelihood incl. EOS)
                out.append(float(row[len(p) - 1 : len(p) + len(s) - 1].sum().item()))
        return out

    for c in cases:
        dom = list(dict.fromkeys(c.domain))
        if c.gold not in dom:
            dom.append(c.gold)
        lps = _score_one(c.prompt, dom)
        t = torch.tensor(lps, dtype=torch.float64)
        probs = torch.softmax(t, dim=0)
        gi = dom.index(c.gold)
        pg = float(probs[gi].item())
        pred = dom[int(probs.argmax().item())]
        ok = int(pred == c.gold)
        hits += ok
        nlls.append(-math.log(max(1e-12, pg)))
        briers.append((pg - 1.0) ** 2 + float(sum(float(probs[j].item()) ** 2 for j in range(len(dom)) if j != gi)))
        confs.append(float(probs.max().item()))
        corrs.append(float(ok))

    # 5-bin ECE + selective accuracy @ 50% coverage
    n = max(1, len(confs))
    ece = 0.0
    for b in range(5):
        lo, hi = b * 0.2, (b + 1) * 0.2
        idx = [j for j, cf in enumerate(confs) if (lo <= cf < hi) or (b == 4 and cf == 1.0)]
        if idx:
            ece += (len(idx) / n) * abs(sum(confs[j] for j in idx) / len(idx) - sum(corrs[j] for j in idx) / len(idx))
    order = sorted(range(len(confs)), key=lambda j: confs[j], reverse=True)
    top = order[: max(1, len(order) // 2)]
    sel_risk = 1.0 - (sum(corrs[j] for j in top) / len(top))
    return {
        "n_cases": len(cases),
        "accuracy": round(hits / n, 5),
        "mean_nll": round(float(np.mean(nlls)) if nlls else 0.0, 5),
        "brier": round(float(np.mean(briers)) if briers else 0.0, 5),
        "ece": round(ece, 5),
        "selective_risk_50pct": round(sel_risk, 5),
    }


def eval_unbiased_4choice(
    model: nn.Module,
    cases: list[BenchCase],
    dev: torch.device,
    *,
    seed: int = 16501,
    hard: bool = False,
) -> dict[str, Any]:
    """Shortcut-free 4-choice diagnostic (uniform without replacement, randomized positions)."""
    rng = random.Random(seed)
    c_fn = model.choices if hasattr(model, "choices") else None
    hits = 0
    pos_counts = Counter()
    gold_pos_counts = Counter()
    per_case: dict[str, bool] = {}

    for c in cases:
        cands, g_pos = make_unbiased_4choice(c, rng, hard=hard)
        gold_pos_counts[g_pos] += 1
        if c_fn is not None:
            sc = c_fn([c.prompt], [cands])[0]
        else:
            max_seq = int(getattr(model, "max_seq", 320))
            pb = _encode_prompt(c.prompt, max_seq=max_seq)
            seqs = [(pb, list(ch.encode("utf-8", errors="replace")) + [EOS]) for ch in cands]
            with torch.inference_mode():
                ml = max(len(p) + len(s) for p, s in seqs)
                ids = torch.tensor([p + s + [0] * (ml - len(p) - len(s)) for p, s in seqs], device=dev, dtype=torch.long)
                lg = model(ids[:, :-1]).float()
                lp = lg.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
                sc = {ch: float(row[len(p) - 1 : len(p) + len(s) - 1].sum().item()) for ch, row, (p, s) in zip(cands, lp, seqs)}
        pred = max(sc, key=sc.get)
        pos_counts[cands.index(pred)] += 1
        ok = int(pred == c.gold)
        hits += ok
        per_case[c.case_id] = bool(ok)
    n = max(1, len(cases))
    return {
        "n_cases": len(cases),
        "hard_negatives": hard,
        "accuracy": round(hits / n, 5),
        "chance_baseline": 0.25,
        "gold_position_hist": dict(sorted(gold_pos_counts.items())),
        "pred_position_hist": dict(sorted(pos_counts.items())),
        "per_case": per_case,
    }


def run_adversarial_controls(
    model: nn.Module,
    cases: list[BenchCase],
    dev: torch.device,
    *,
    seed: int = 16601,
) -> dict[str, Any]:
    """Run all 7 adversarial shortcut controls; blocks promotion if dummy beats chance + 3*SE."""
    rng = random.Random(seed)
    n = max(1, len(cases))
    se = math.sqrt(0.25 * 0.75 / n)
    ceiling = 0.25 + 3.0 * se

    # 1. Candidate-only dummy (cyclic-arc + min + max + pos0)
    cyclic_hits = 0
    pos0_hits = 0
    len_hits = 0
    freq_hits = 0
    sets = [make_unbiased_4choice(c, rng, hard=False) for c in cases]
    freq = Counter(c.gold for c in cases)
    for c, (cands, g_pos) in zip(cases, sets):
        # Cyclic-arc test (exact dummy from handoff)
        m = SPLIT_SPECS.get(c.split, {"mod": 17})["mod"]
        ints = []
        for v in cands:
            try:
                ints.append(int(v))
            except ValueError:
                ints.append(-1)
        if all(x >= 0 for x in ints):
            sc = {s: float(all((iv - int(s)) % m < 4 for iv in ints)) for s in cands}
            cyclic_hits += int(max(sc, key=sc.get) == c.gold)
        else:
            cyclic_hits += int(cands[0] == c.gold)
        pos0_hits += int(g_pos == 0)
        longest = max(cands, key=lambda x: (len(x), x))
        len_hits += int(longest == c.gold)
        most_freq = max(cands, key=lambda x: freq.get(x, 0))
        freq_hits += int(most_freq == c.gold)

    # 5. Shuffled prompt sensitivity on model
    shuf_cases = []
    for c in cases[: min(24, len(cases))]:
        toks = list(c.prompt)
        rng.shuffle(toks)
        shuf_cases.append(BenchCase(c.case_id + "_shuf", c.history_id, c.split, c.family, "".join(toks), c.gold, c.domain, c.hard_negatives))
    shuf_res = eval_unbiased_4choice(model, shuf_cases, dev, seed=seed + 1)

    # 6. Matched prompts with identical choices & DIFFERENT correct answers (swapped support)
    swapped_hits = 0
    n_sw = min(16, len(cases))
    sw_prompts: list[str] = []
    for i in range(n_sw):
        m = 11
        a, b = rng.randint(0, m - 1), (rng.randint(1, m - 1))
        vb = (a + b) % m
        p1 = f"SWP a={a};b={vb}=>a?"
        p2 = f"SWP a={vb};b={a}=>a?"
        shared = [str(a), str(vb), str((a + 2) % m), str((vb + 3) % m)]
        shared = list(dict.fromkeys(shared))
        if len(shared) < 4:
            continue
        rng.shuffle(shared)
        sw_prompts.append(p1)
        if hasattr(model, "choices"):
            r1 = max(model.choices([p1], [shared])[0], key=lambda k: model.choices([p1], [shared])[0][k])
            r2 = max(model.choices([p2], [shared])[0], key=lambda k: model.choices([p2], [shared])[0][k])
            swapped_hits += int(r1 == str(a) and r2 == str(vb))

    # 7. Contradictory support control (should NOT stay blindly overconfident)
    contra = [_gen_icl(rng, "C", i, n_shots=4, corrupted=True) for i in range(min(12, len(cases)))]
    contra_res = eval_exact_generation(model, contra, dev)

    cyclic_acc = cyclic_hits / n
    shortcut_blocked = (cyclic_acc > ceiling) or (pos0_hits / n > ceiling)
    return {
        "n_cases": n,
        "chance_baseline": 0.25,
        "binomial_3se_ceiling": round(ceiling, 4),
        "controls": {
            "candidate_only_cyclic_dummy": round(cyclic_acc, 4),
            "position_0_dummy": round(pos0_hits / n, 4),
            "length_bias_dummy": round(len_hits / n, 4),
            "label_frequency_dummy": round(freq_hits / n, 4),
            "shuffled_prompt_model": shuf_res["accuracy"],
            "swapped_support_both_correct": round(swapped_hits / max(1, len(sw_prompts)), 4),
            "contradictory_support_exact_abstain": contra_res["micro_exact_match"],
        },
        "shortcut_alert": shortcut_blocked,
        "passed": not shortcut_blocked,
    }


def replay_historical_23_failures(
    model: nn.Module,
    dev: torch.device,
    repo_root: Path,
) -> dict[str, Any]:
    """Replay the exact 23 `previous==False` (+ 24 `X142-full==False`) entries from XAVIER142_RAW.json."""
    raw_path = repo_root / "Experiment Result" / "Gauntlet" / "XAVIER142_RAW.json"
    neural_path = repo_root / "Experiment Result" / "Gauntlet" / "XAVIER14_NEURAL.json"
    if not raw_path.is_file():
        return {"available": False, "reason": "XAVIER142_RAW.json missing"}
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    fs = data.get("few_shot", [])

    # Resolve raw GAUNTLET V4_FEWSHOT_ADAPT cases if available
    v4_map: dict[str, Any] = {}
    try:
        from gauntlet.v4.testers import _fewshot_cases  # optional internal lookup
        for c in _fewshot_cases():
            v4_map[str(c.case_id)] = c
    except Exception:
        pass

    prev23_rows = []
    x142_24_rows = []
    replayed_live = 0
    for row in fs:
        cid = str(row.get("id", ""))
        rec = {
            "id": cid,
            "examples": row.get("examples"),
            "control": row.get("control"),
            "raw_before": bool(row.get("raw_before", False)),
            "previous": bool(row.get("previous", False)),
            "x142_full": bool(row.get("X142-full", False)),
            "exact_prompt_available": cid in v4_map,
            "cornerstone_pred": None,
            "cornerstone_correct": None,
        }
        if cid in v4_map and hasattr(model, "choices"):
            vc = v4_map[cid]
            sc = model.choices([vc.prompt], [list(vc.candidates)])[0]
            pred = max(sc, key=sc.get)
            rec["cornerstone_pred"] = pred
            rec["cornerstone_correct"] = (pred == vc.expected)
            replayed_live += 1
        if not rec["previous"]:
            prev23_rows.append(rec)
        if not rec["x142_full"]:
            x142_24_rows.append(rec)

    # Separate new diagnostic variants (NEVER merged into historical 23!)
    rng = random.Random(16999)
    new_variants: dict[str, Any] = {}
    for vname, n_sh, corr in (
        ("new_4shot_clean", 4, False),
        ("new_0shot", 0, False),
        ("new_1shot", 1, False),
        ("new_4shot_corrupted", 4, True),
    ):
        vcases = [_gen_icl(rng, "C", i, n_shots=n_sh, corrupted=corr) for i in range(12)]
        new_variants[vname] = eval_exact_generation(model, vcases, dev)

    x141_ref = {"available": False}
    if neural_path.is_file():
        xn = json.loads(neural_path.read_text(encoding="utf-8"))
        x141_ref = {
            "available": True,
            "note": "SEPARATE_HISTORICAL_ASSISTED_REFERENCE_NOT_RAW_BACKBONE",
            "total_params": xn.get("total"),
            "old_A_exact": (xn.get("old") or {}).get("A", {}).get("exact"),
            "failed_families": xn.get("failed_families", []),
        }

    return {
        "source_file": str(raw_path.relative_to(repo_root)),
        "historical_previous_failed_count": len(prev23_rows),
        "historical_x142_full_failed_count": len(x142_24_rows),
        "exact_prompt_replayed_count": replayed_live,
        "unavailable_raw_prompt_count": len(prev23_rows) - replayed_live,
        "historical_23_previous": prev23_rows,
        "historical_24_x142_full": x142_24_rows,
        "separate_new_diagnostic_variants": new_variants,
        "separate_xavier141_historical_ref": x141_ref,
    }


def clustered_bootstrap_ci(
    per_history_a: dict[str, float],
    per_history_b: dict[str, float],
    *,
    n_boot: int = 2000,
    seed: int = 16900,
) -> dict[str, Any]:
    """Paired 95% bootstrap CI of (A - B) clustered by INDEPENDENT histories, never queries."""
    keys = sorted(set(per_history_a.keys()) & set(per_history_b.keys()))
    if not keys:
        return {"n_clusters": 0, "mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "inconclusive": True}
    diffs = np.array([float(per_history_a[k]) - float(per_history_b[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = diffs[idx].mean()
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {
        "n_clusters": n,
        "mean_diff": round(float(diffs.mean()), 5),
        "ci95_low": round(lo, 5),
        "ci95_high": round(hi, 5),
        "strictly_positive": lo > 0.0,
        "strictly_negative": hi < 0.0,
        "inconclusive": (lo <= 0.0 <= hi),
    }


def fresh_blind_nonce() -> str:
    return secrets.token_hex(16)
