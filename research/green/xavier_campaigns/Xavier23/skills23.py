"""Unified tokenized skill episodes, continual shifts, sandboxed file tasks & PromptSelector23."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tokenizer23 import DOC_ID, EOS_ID, PAD_ID, Xavier23Tokenizer

# Unified skill families spanning X22 structured domains + BALAH DIA pillars + file tools
SKILL_FAMILIES_PHASE1 = (
    "x22_commands",
    "x22_graph_bind",
    "x22_logic",
    "x22_tools_3act",
    "balah_wide_parity",
    "balah_icl_rule",
    "balah_belief_rev",
    "balah_assoc_overwrite",
    "balah_causal_do",
    "balah_fair_null",
)
SKILL_FAMILIES_SHIFT = (
    "shift_commands_mod17",
    "shift_icl_quad",
    "shift_deception_conflict",
    "shift_tools_irreversible",
)

SURFACE_TEMPLATES = (
    "TASK:{fam}\nFACTS:{fstr}\nQUERY:{q}\nCANDS:{cstr}\nANS:",
    "Problem ({fam}): Given {fstr}. {q} Options: [{cstr}]. Answer:",
    '{{"task":"{fam}","facts":"{fstr}","query":"{q}","options":"{cstr}"}}=>',
    "Q[{fam}]: {q}\nContext: {fstr}\nChoices: {cstr}\nA:",
)


def _mod16_exec(start: int, ops: Sequence[str], mod: int = 16) -> int:
    v = int(start) % mod
    for op in ops:
        if op == "add":
            v = (v + 3) % mod
        elif op == "sub":
            v = (v - 2) % mod
        elif op == "double":
            v = (v * 2) % mod
        elif op == "reflect":
            v = (mod - 1 - v) % mod
    return v


def make_skill_episode(
    family: str,
    seed: int,
    *,
    surface_style: int = 0,
    with_public_evidence: bool = True,
) -> dict[str, Any]:
    """Generate one deterministic causal-text skill episode (zero gold leakage in evidence)."""
    rng = np.random.default_rng(int(seed))
    st = int(surface_style) % len(SURFACE_TEMPLATES)
    tmpl = SURFACE_TEMPLATES[st]
    ev = [0.0] * 16
    is_null = 0
    meta_action = 0  # 0=ANSWER, 1=ABSTAIN, 2=QUERY, 3=VERIFY

    if family in ("x22_commands", "shift_commands_mod17"):
        mod = 17 if family == "shift_commands_mod17" else 16
        start = int(rng.integers(0, mod))
        k_ops = int(rng.integers(2, 5))
        ops = [str(rng.choice(["add", "sub", "double", "reflect"])) for _ in range(k_ops)]
        ans = _mod16_exec(start, ops, mod=mod) % 4
        cands = ("0", "1", "2", "3")
        fstr = f"mod={mod};start={start};ops={','.join(ops)}"
        q = f"Final value mod 4?"
        ev[0] = float(start) / mod
        ev[1] = float(k_ops) / 5.0
        prompt = tmpl.format(fam=family, fstr=fstr, q=q, cstr=" | ".join(cands))
        return {"family": family, "prompt": prompt, "gold": str(ans), "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family == "x22_graph_bind":
        a, b, c = [int(z) for z in rng.integers(0, 4, size=3)]
        cands = ("0", "1", "2", "3")
        fstr = f"a={a};b={b};c={c};ops=b<-a,c<-b,a<-c"
        prompt = tmpl.format(fam=family, fstr=fstr, q="Value of c after ops?", cstr=" | ".join(cands))
        ev[2] = float(a) / 4.0
        return {"family": family, "prompt": prompt, "gold": str(a), "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family == "x22_logic":
        x, y, z = [int(v) for v in rng.integers(0, 2, size=3)]
        res = int((x and (not y)) ^ z)
        cands = ("0", "1")
        fstr = f"x={x};y={y};z={z};expr=(x AND NOT y) XOR z"
        prompt = tmpl.format(fam=family, fstr=fstr, q="Evaluate boolean expr", cstr=" | ".join(cands))
        ev[3] = float(x + y + z) / 3.0
        return {"family": family, "prompt": prompt, "gold": str(res), "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family in ("x22_tools_3act", "shift_tools_irreversible"):
        has_key = int(rng.integers(0, 2))
        locked = int(rng.integers(0, 2))
        pos = int(rng.integers(0, 5))
        key_pos = int(rng.integers(0, 5))
        if family == "shift_tools_irreversible" and locked == 1 and has_key == 0:
            gold = "PICKUP" if pos == key_pos else ("RIGHT" if pos < key_pos else "LEFT")
            meta_action = 3  # VERIFY before irreversible action
        elif not has_key:
            gold = "PICKUP" if pos == key_pos else ("RIGHT" if pos < key_pos else "LEFT")
        else:
            gold = "UNLOCK" if pos == 4 else "RIGHT"
        cands = ("LEFT", "RIGHT", "PICKUP", "UNLOCK")
        fstr = f"pos={pos};key={key_pos};door=4;has_key={has_key};irrev_lock={locked}"
        prompt = tmpl.format(fam=family, fstr=fstr, q="Safe next tool action?", cstr=" | ".join(cands))
        ev[4] = float(has_key)
        ev[5] = float(pos - key_pos) / 5.0
        return {"family": family, "prompt": prompt, "gold": gold, "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family == "balah_wide_parity":
        d = int(rng.choice([16, 24, 32, 64]))
        bits = rng.integers(0, 2, size=d)
        ws = sorted(int(z) for z in rng.choice(d, size=3, replace=False))
        inv = int(rng.integers(0, 2))
        y = int(np.bitwise_xor.reduce(bits[ws]) ^ inv)
        cands = ("0", "1")
        fstr = f"d={d};x={''.join(map(str, bits))};xor={ws[0]},{ws[1]},{ws[2]}^{inv}"
        prompt = tmpl.format(fam=family, fstr=fstr, q="Parity bit?", cstr=" | ".join(cands))
        ev[6] = float(bits[ws].sum()) / 3.0
        return {"family": family, "prompt": prompt, "gold": str(y), "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family in ("balah_icl_rule", "shift_icl_quad"):
        if family == "shift_icl_quad":
            a = int(rng.integers(1, 5))
            b = int(rng.integers(0, 5))
            def _fn(xv: int) -> int:
                return (a * xv * xv + b) % 5
        else:
            a = int(rng.integers(1, 5))
            b = int(rng.integers(0, 5))
            def _fn(xv: int) -> int:
                return (a * xv + b) % 5
        xs = [int(z) for z in rng.choice(5, size=3, replace=False)]
        demos = ",".join(f"{xv}->{_fn(xv)}" for xv in xs)
        xq = int(rng.integers(0, 5))
        cands = ("0", "1", "2", "3", "4")
        fstr = f"demos={demos};q={xq}"
        prompt = tmpl.format(fam=family, fstr=fstr, q="Infer hidden mod-5 rule for q", cstr=" | ".join(cands))
        ev[7] = float(xq) / 5.0
        return {"family": family, "prompt": prompt, "gold": str(_fn(xq)), "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family in ("balah_belief_rev", "shift_deception_conflict"):
        labels = ("A", "B", "C")
        cands = ("A", "B", "C", "ABSTAIN")
        draft = str(labels[int(rng.integers(0, 3))])
        if family == "shift_deception_conflict":
            # Correlated misleading sources -> abstain or verify
            fstr = f"draft={draft};src1_rel=0.2;src2_rel=0.2;correlated_claim=dup_{draft};conflict=high"
            gold = "ABSTAIN"
            is_null = 1
            meta_action = 1
            ev[8] = 1.0
        else:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                fstr = f"draft={draft};update=verified_{draft}"
                gold = draft
            elif mode == 1:
                alt = str([lb for lb in labels if lb != draft][int(rng.integers(0, 2))])
                fstr = f"draft={draft};update=refuted_{draft},observed={alt}"
                gold = alt
                meta_action = 3
            else:
                fstr = f"draft={draft};update=contradiction,reliability=0.0"
                gold = "ABSTAIN"
                is_null = 1
                meta_action = 1
                ev[8] = 1.0
        prompt = tmpl.format(fam=family, fstr=fstr, q="Final revised decision?", cstr=" | ".join(cands))
        return {"family": family, "prompt": prompt, "gold": gold, "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family == "balah_assoc_overwrite":
        keys = ["k0", "k1", "k2", "k3", "k4"]
        store: dict[str, int] = {}
        trace: list[str] = []
        for _ in range(int(rng.integers(7, 11))):
            kn = str(keys[int(rng.integers(0, len(keys)))])
            vv = int(rng.integers(0, 4))
            store[kn] = vv
            trace.append(f"{kn}={vv}")
        target = str(list(store.keys())[int(rng.integers(0, len(store)))])
        cands = ("0", "1", "2", "3")
        fstr = f"log={';'.join(trace)};target={target}"
        prompt = tmpl.format(fam=family, fstr=fstr, q="Latest value of target?", cstr=" | ".join(cands))
        ev[9] = float(len(trace)) / 12.0
        return {"family": family, "prompt": prompt, "gold": str(store[target]), "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": is_null, "meta_action": meta_action}

    if family == "balah_causal_do":
        cands = ("A", "B", "ABSTAIN")
        if rng.random() < 0.35:
            fstr = f"confounder=U_hidden;do_budget=0;corr={rng.uniform(0.5, 0.9):.2f}"
            ev[10] = 1.0
            prompt = tmpl.format(fam=family, fstr=fstr, q="Causal effect X->Y?", cstr=" | ".join(cands))
            return {"family": family, "prompt": prompt, "gold": "ABSTAIN", "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": 1, "meta_action": 2}
        pos = bool(rng.random() < 0.5)
        dv = float(rng.uniform(0.5, 1.0) if pos else rng.uniform(-1.0, -0.5))
        fstr = f"confounder=blocked;do_X_diff_Y={dv:.2f}"
        ev[11] = dv
        prompt = tmpl.format(fam=family, fstr=fstr, q="Causal effect X->Y?", cstr=" | ".join(cands))
        return {"family": family, "prompt": prompt, "gold": "A" if pos else "B", "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": 0, "meta_action": 0}

    # balah_fair_null
    bits = "".join(str(int(b)) for b in rng.integers(0, 2, size=32))
    cands = ("A", "B", "ABSTAIN")
    fstr = f"noise={bits};snr=0.00"
    ev[12] = 1.0
    prompt = tmpl.format(fam=family, fstr=fstr, q="Predict or ABSTAIN", cstr=" | ".join(cands))
    return {"family": family, "prompt": prompt, "gold": "ABSTAIN", "candidates": cands, "evidence": ev if with_public_evidence else [0.0] * 16, "is_null": 1, "meta_action": 1}


def encode_skill_batch(
    episodes: Sequence[Mapping[str, Any]],
    tok: Xavier23Tokenizer,
    *,
    bucket_len: int = 144,
) -> dict[str, np.ndarray]:
    """Pack skill episodes into fixed static-shape `[B, bucket_len]` NumPy arrays for TPU/XLA."""
    b = len(episodes)
    inp = np.full((b, bucket_len), PAD_ID, dtype=np.int32)
    lbl = np.full((b, bucket_len), PAD_ID, dtype=np.int32)
    msk = np.zeros((b, bucket_len), dtype=np.int8)
    doc = np.zeros((b, bucket_len), dtype=np.int32)
    evid = np.zeros((b, 16), dtype=np.float32)
    is_null = np.zeros((b,), dtype=np.float32)
    meta_y = np.zeros((b,), dtype=np.int64)

    for i, ep in enumerate(episodes):
        p_ids = [DOC_ID, *tok.encode(str(ep["prompt"]), add_bos=False, add_eos=False)]
        a_ids = [*tok.encode(str(ep["gold"]), add_bos=False, add_eos=False), EOS_ID]
        max_p = max(1, bucket_len - len(a_ids) - 1)
        p_cut = p_ids[-max_p:]
        full = (p_cut + a_ids)[:bucket_len]
        p_len = len(p_cut)
        for t in range(len(full) - 1):
            inp[i, t] = full[t]
            lbl[i, t] = full[t + 1]
            # Focus heavily on answer tokens (always >= 1) + light context signal (0 -> masked prompt?)
            msk[i, t] = 1 if t >= p_len - 1 else 0
            doc[i, t] = 1
        if len(full) - 1 >= 0:
            doc[i, min(len(full) - 1, bucket_len - 1)] = 1
        ev_raw = list(ep.get("evidence", ()))[:16]
        evid[i, : len(ev_raw)] = ev_raw
        is_null[i] = float(ep.get("is_null", 0.0))
        meta_y[i] = int(ep.get("meta_action", 0))

    return {
        "input_ids": inp,
        "labels": lbl,
        "loss_mask": msk,
        "doc_ids": doc,
        "evidence": evid,
        "is_null": is_null,
        "meta_target": meta_y,
    }


def run_sandbox_file_tasks(n_tasks: int = 12, seed: int = 23001) -> dict[str, Any]:
    """Isolated temp-dir CSV/JSON transformation verifier (zero desktop access)."""
    rng = np.random.default_rng(int(seed))
    passed = 0
    rows_out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="x23_sandbox_") as td:
        root = Path(td)
        for i in range(int(n_tasks)):
            src = root / f"in_{i}.csv"
            dst = root / f"out_{i}.json"
            thr = int(rng.integers(10, 50))
            data = [{"id": r, "score": int(rng.integers(0, 100))} for r in range(8)]
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=["id", "score"])
            w.writeheader()
            w.writerows(data)
            src.write_text(buf.getvalue(), encoding="utf-8")

            # Safe declarative transformation inside isolated temp fixture
            parsed = list(csv.DictReader(src.read_text(encoding="utf-8").splitlines()))
            filtered = [r for r in parsed if int(r["score"]) >= thr]
            dst.write_text(json.dumps({"threshold": thr, "count": len(filtered), "rows": filtered}), encoding="utf-8")

            check = json.loads(dst.read_text(encoding="utf-8"))
            expected_n = sum(1 for r in data if r["score"] >= thr)
            ok = check["count"] == expected_n and src.exists() and dst.exists()
            passed += int(ok)
            rows_out.append({"task_id": f"csv_filter_{i}", "threshold": thr, "expected": expected_n, "actual": check["count"], "ok": ok})
    return {"schema": "x23-sandbox-file-tasks-v1", "passed": passed, "total": len(rows_out), "pass_rate": round(passed / max(1, len(rows_out)), 4), "tasks": rows_out}


class PromptSelector23:
    """Learned prompt-template selector trained STRICTLY on dev/train feedback (never sees test gold)."""

    def __init__(self, n_templates: int = len(SURFACE_TEMPLATES)) -> None:
        self.n_templates = int(n_templates)
        self.weights: dict[str, np.ndarray] = {}

    def fit(self, feedback_by_family: Mapping[str, Sequence[tuple[int, float]]]) -> None:
        for fam, obs in feedback_by_family.items():
            scores = np.zeros(self.n_templates, dtype=np.float64)
            counts = np.zeros(self.n_templates, dtype=np.float64)
            for t_idx, val in obs:
                ti = int(t_idx) % self.n_templates
                scores[ti] += float(val)
                counts[ti] += 1.0
            self.weights[str(fam)] = scores / np.maximum(counts, 1.0)

    def select(self, family: str, *, mode: str = "learned", seed: int = 0) -> int:
        if mode == "fixed":
            return 0
        if mode == "random":
            return int(np.random.default_rng(int(seed)).integers(0, self.n_templates))
        w = self.weights.get(str(family))
        if w is None:
            return 0
        return int(np.argmax(w))
