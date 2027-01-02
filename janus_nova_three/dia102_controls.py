"""DIA-102 Shortcut Controls & Diagnostic Baselines (explicitly labels privileged oracle!)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from .dia102_benchmark import CounterfactualPair, RenderedExample, execute_memory_oracle, execute_plan_oracle


def _predict_single(kind: str, ex: RenderedExample, state: dict[str, Any]) -> str:
    cands = ex.candidates
    if kind == "PRIVILEGED_STRUCTURED_ORACLE":
        if ex.problem.family == "planning":
            m = ex.problem.meta
            return execute_plan_oracle(m["pos"], m["key_pos"], m["door_pos"], m["has_key"])
        return execute_memory_oracle(ex.problem.events, ex.problem.query_entity, ex.problem.query_op)

    if kind == "majority_class":
        maj = state["majority"].get(ex.problem.family, cands[0])
        return maj if maj in cands else cands[0]

    if kind == "always_first_value":
        for ev in ex.problem.events:
            if len(ev) >= 3 and str(ev[2]) in cands:
                return str(ev[2])
        return cands[0]

    if kind == "always_last_value":
        for ev in reversed(ex.problem.events):
            if len(ev) >= 3 and str(ev[2]) in cands:
                return str(ev[2])
        return cands[0]

    if kind == "fourth_write_copy":
        writes = [str(ev[2]) for ev in ex.problem.events if ev[0] in ("WRITE", "UPDATE") and str(ev[2]) in cands]
        return writes[3] if len(writes) >= 4 else (writes[-1] if writes else cands[0])

    if kind == "any_delete_detector":
        if any(ev[0] == "DELETE" for ev in ex.problem.events) and "NONE" in cands:
            return "NONE"
        for ev in ex.problem.events:
            if len(ev) >= 3 and str(ev[2]) in cands:
                return str(ev[2])
        return cands[0]

    if kind == "recency_weighted":
        scores: Counter[str] = Counter()
        for t, ev in enumerate(ex.problem.events):
            if len(ev) >= 3 and str(ev[2]) in cands:
                scores[str(ev[2])] += math.exp(0.35 * t)
        return scores.most_common(1)[0][0] if scores else cands[0]

    if kind in ("bag_of_bytes", "char_bigram"):
        toks = _extract_feats(ex.prompt, kind)
        best_c, best_s = cands[0], -1e18
        log_nb = state[kind]
        for c in cands:
            sc = log_nb["prior"].get(c, -10.0)
            cnt_c = log_nb["counts"].get(c, {})
            denom = log_nb["totals"].get(c, 1.0)
            for tok in toks:
                sc += math.log((cnt_c.get(tok, 0.0) + 1.0) / (denom + 256.0))
            if sc > best_s:
                best_s, best_c = sc, c
        return best_c

    if kind == "nearest_train_example":
        q_set = set(_extract_feats(ex.prompt, "char_bigram"))
        best_j, best_ans = -1.0, cands[0]
        for tr_set, tr_g in state["nn"]:
            if tr_g not in cands:
                continue
            inter = len(q_set & tr_set)
            union = max(1, len(q_set | tr_set))
            j = inter / union
            if j > best_j:
                best_j, best_ans = j, tr_g
        return best_ans

    raise ValueError(f"Unknown control baseline: {kind!r}")


def _extract_feats(text: str, kind: str) -> list[str]:
    if kind == "bag_of_bytes":
        return list(text)
    return [text[i : i + 2] for i in range(max(0, len(text) - 1))]


def fit_control_state(train_examples: list[RenderedExample]) -> dict[str, Any]:
    fam_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bob_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bob_tot: Counter[str] = Counter()
    bi_counts: dict[str, Counter[str]] = defaultdict(Counter)
    bi_tot: Counter[str] = Counter()
    cls_cnt: Counter[str] = Counter()
    nn_rows: list[tuple[set[str], str]] = []

    for ex in train_examples:
        g = ex.gold
        fam_counts[ex.problem.family][g] += 1
        cls_cnt[g] += 1
        for tok in _extract_feats(ex.prompt, "bag_of_bytes"):
            bob_counts[g][tok] += 1
            bob_tot[g] += 1
        bi = _extract_feats(ex.prompt, "char_bigram")
        for tok in bi:
            bi_counts[g][tok] += 1
            bi_tot[g] += 1
        if len(nn_rows) < 250:
            nn_rows.append((set(bi), g))

    n_all = max(1, sum(cls_cnt.values()))
    prior = {c: math.log((v + 1.0) / (n_all + len(cls_cnt))) for c, v in cls_cnt.items()}
    return {
        "majority": {fam: cnt.most_common(1)[0][0] for fam, cnt in fam_counts.items()},
        "bag_of_bytes": {"prior": prior, "counts": bob_counts, "totals": bob_tot},
        "char_bigram": {"prior": prior, "counts": bi_counts, "totals": bi_tot},
        "nn": nn_rows,
    }


CONTROL_KINDS = (
    "majority_class",
    "always_first_value",
    "always_last_value",
    "fourth_write_copy",
    "any_delete_detector",
    "recency_weighted",
    "bag_of_bytes",
    "char_bigram",
    "nearest_train_example",
    "PRIVILEGED_STRUCTURED_ORACLE",
)


def evaluate_controls(
    train_examples: list[RenderedExample],
    eval_examples: list[RenderedExample],
    cf_pairs: list[CounterfactualPair],
) -> dict[str, Any]:
    state = fit_control_state(train_examples)
    out: dict[str, Any] = {}
    for kind in CONTROL_KINDS:
        single_ok = sum(1 for ex in eval_examples if _predict_single(kind, ex, state) == ex.gold)
        by_cf: dict[str, list[int]] = defaultdict(list)
        for pair in cf_pairs:
            pa = _predict_single(kind, pair.a, state)
            pb = _predict_single(kind, pair.b, state)
            by_cf[pair.cf_family].append(int(pa == pair.a.gold and pb == pair.b.gold))
        cf_scores = {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_cf.items())}
        all_p = [x for v in by_cf.values() for x in v]
        out[kind] = {
            "privileged": (kind == "PRIVILEGED_STRUCTURED_ORACLE"),
            "single_acc": round(single_ok / max(1, len(eval_examples)), 4),
            "cf_pair_mean": round(sum(all_p) / max(1, len(all_p)), 4),
            "cf_by_family": cf_scores,
        }
    return out
