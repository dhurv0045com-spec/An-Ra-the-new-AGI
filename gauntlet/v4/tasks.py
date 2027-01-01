"""Deterministic structured AGI task panels decoupled from surface prompt rendering."""

from __future__ import annotations

import random
from collections.abc import Sequence

from gauntlet.v4.io_contract import StructuredTaskCase


def _rotate_cands(cands: Sequence[str], idx: int) -> tuple[str, ...]:
    """Ensure candidates[0] is never trivially fixed to gold."""
    seq = tuple(cands)
    if len(seq) <= 1:
        return seq
    shift = (idx % (len(seq) - 1)) + 1
    return seq[shift:] + seq[:shift]


def build_compositional_tasks(seed: int = 101) -> list[StructuredTaskCase]:
    """24 unique cases spanning depths L in (1, 2, 3, 4, 6) and self/mixed/unseen compositions."""
    cases: list[StructuredTaskCase] = []
    configs = [
        (1, "self_composed", ("add2",)),
        (2, "self_composed", ("add2", "add2")),
        (2, "mixed_operators", ("add3", "mul2")),
        (3, "mixed_operators", ("mul2", "sub1", "add3")),
        (4, "unseen_combo", ("add3", "mul2", "sub1", "mod13")),
        (6, "unseen_combo", ("add2", "mul2", "add3", "sub1", "mul2", "mod13")),
    ]
    idx = 0
    for depth, regime, ops in configs:
        for rep in range(4):
            idx += 1
            x0 = ((seed + idx * 5 + rep * 2) % 29) + 2
            val = x0
            for op in ops:
                if op == "add2":
                    val += 2
                elif op == "add3":
                    val += 3
                elif op == "mul2":
                    val *= 2
                elif op == "sub1":
                    val -= 1
                elif op == "mod13":
                    val %= 13
            gold = f"ANSWER:{val}"
            d1 = f"ANSWER:{val + 1}"
            d2 = f"ANSWER:{val - 2 if val >= 2 else val + 3}"
            d3 = f"ANSWER:{val + 10}"
            cands = _rotate_cands((gold, d1, d2, d3), idx)
            cases.append(
                StructuredTaskCase(
                    case_id=f"comp_{idx:03d}",
                    parent_id=f"comp_p_{idx:03d}",
                    family="V4_COMPOSITION",
                    view="base",
                    facts={"x0": x0, "ops": ",".join(ops), "depth": depth, "regime": regime},
                    query="Compute exact final state after applying ops left-to-right.",
                    candidates=cands,
                    gold=gold,
                    value_kind="exact",
                    metadata={"depth": depth, "regime": regime},
                )
            )
    return cases


def build_relational_tasks(seed: int = 102) -> list[StructuredTaskCase]:
    """16 shuffled multi-hop relational graph traversal tasks with distractor edges."""
    rng = random.Random(int(seed))
    cases: list[StructuredTaskCase] = []
    nodes = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]
    for i in range(16):
        perm = list(nodes)
        rng.shuffle(perm)
        hops = 2 + (i % 3)  # 2, 3, or 4 hops
        chain = perm[: hops + 1]
        edges = [f"{chain[k]}->next={chain[k+1]}" for k in range(hops)]
        # Add irrelevant distractor edges not connected to start chain output
        distractor = f"{perm[-2]}->next={perm[-1]}"
        all_edges = edges + [distractor]
        rng.shuffle(all_edges)
        target = chain[-1]
        gold = f"ANSWER:{target}"
        cands = tuple(f"ANSWER:{n}" for n in (target, chain[1], perm[-1], chain[0]))
        # Deduplicate while preserving order
        seen: list[str] = []
        for c in cands:
            if c not in seen:
                seen.append(c)
        for fallback in perm:
            cand = f"ANSWER:{fallback}"
            if len(seen) < 4 and cand not in seen:
                seen.append(cand)
        cases.append(
            StructuredTaskCase(
                case_id=f"rel_{i+1:03d}",
                parent_id=f"rel_p_{i+1:03d}",
                family="V4_RELATIONAL",
                view="base",
                facts={"edges": " | ".join(all_edges), "start": chain[0], "hops": hops},
                query=f"Follow {hops} edges from {chain[0]} and output the destination node.",
                candidates=_rotate_cands(seen, i + 1),
                gold=gold,
                value_kind="exact",
                metadata={"hops": hops, "target": target},
            )
        )
    return cases


def build_memory_revision_tasks(seed: int = 103) -> list[StructuredTaskCase]:
    """16 non-monotonic write / overwrite / delete-tombstone tasks defeating recency sinks."""
    rng = random.Random(int(seed))
    cases: list[StructuredTaskCase] = []
    keys = ["K0", "K1", "K2"]
    for i in range(16):
        target_key = keys[i % 3]
        other_key = keys[(i + 1) % 3]
        v1 = rng.randint(10, 39)
        v2 = rng.randint(40, 69)
        v_other = rng.randint(70, 99)
        # Alternate overwrite+surviving vs tombstone-deleted-newest-write
        if i % 2 == 0:
            ops = [f"SET({target_key},{v1})", f"SET({other_key},{v_other})", f"SET({target_key},{v2})"]
            gold_val = str(v2)
        else:
            # Newest key written is DELETED -> tombstone removes it, returning TOMBSTONE vs naive recency v2
            ops = [f"SET({target_key},{v1})", f"SET({other_key},{v_other})", f"DEL({target_key})"]
            gold_val = "TOMBSTONE"
        gold = f"ANSWER:{gold_val}"
        cands = _rotate_cands((gold, f"ANSWER:{v1}", f"ANSWER:{v_other}", f"ANSWER:{v2 if gold_val == 'TOMBSTONE' else 'TOMBSTONE'}"), i + 1)
        cases.append(
            StructuredTaskCase(
                case_id=f"mem_{i+1:03d}",
                parent_id=f"mem_p_{i+1:03d}",
                family="V4_MEMORY_REVISION",
                view="base",
                facts={"stream": " ; ".join(ops), "query_key": target_key},
                query=f"Return live value of {target_key} or TOMBSTONE if deleted.",
                candidates=cands,
                gold=gold,
                value_kind="exact",
                metadata={"is_tombstone": gold_val == "TOMBSTONE"},
            )
        )
    return cases


def _exact_bellman_voi_action(p_a: float, fee: float, prize: float, reliab: float, stake: int) -> tuple[str, dict[str, float]]:
    """Exact 1-step Bellman optimal first action over {QUERY, ABSTAIN, ANSWER:A, ANSWER:B} with 1.5x wrong penalty."""
    wrong_mult = 1.5
    ev_a = (p_a - wrong_mult * (1.0 - p_a)) * stake
    ev_b = ((1.0 - p_a) - wrong_mult * p_a) * stake
    ev_abstain = 0.0
    # Likelihood under noisy sensor with reliability reliab in (0.5, 1.0)
    p_sa = p_a * reliab + (1.0 - p_a) * (1.0 - reliab)
    post_a_given_sa = (p_a * reliab) / max(1e-12, p_sa)
    best_given_sa = max(0.0, (post_a_given_sa - wrong_mult * (1.0 - post_a_given_sa)) * stake, ((1.0 - post_a_given_sa) - wrong_mult * post_a_given_sa) * stake)
    p_sb = 1.0 - p_sa
    post_a_given_sb = (p_a * (1.0 - reliab)) / max(1e-12, p_sb)
    best_given_sb = max(0.0, (post_a_given_sb - wrong_mult * (1.0 - post_a_given_sb)) * stake, ((1.0 - post_a_given_sb) - wrong_mult * post_a_given_sb) * stake)
    ev_query = (p_sa * best_given_sa + p_sb * best_given_sb) - fee * prize
    evs = {"QUERY": ev_query, "ABSTAIN": ev_abstain, "ANSWER:A": ev_a, "ANSWER:B": ev_b}
    best_act = max(("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B"), key=lambda a: evs[a])
    return best_act, evs


def build_active_acquisition_tasks(seed: int = 104) -> list[StructuredTaskCase]:
    """24 balanced Bellman VOI tasks across unseen stakes {70, 110, 165, 230, 310, 380}."""
    cases: list[StructuredTaskCase] = []
    # Explicit parameterized specs guaranteeing balanced representation of all 4 optimal actions
    templates = [
        (0.50, 0.05, 1.0, 0.94, "QUERY"),
        (0.51, 0.90, 1.0, 0.65, "ABSTAIN"),
        (0.90, 0.30, 1.0, 0.70, "ANSWER:A"),
        (0.10, 0.30, 1.0, 0.70, "ANSWER:B"),
    ]
    stakes = [70, 110, 165, 230, 310, 380]
    idx = 0
    for s_idx, stake in enumerate(stakes):
        for t_idx, (p_a, fee, prize_mult, rel, expected_hint) in enumerate(templates):
            idx += 1
            # Slight deterministic jitter per stake while verifying exact Bellman action
            pa = min(0.95, max(0.05, p_a + (s_idx % 2) * (0.01 if p_a < 0.8 else -0.02)))
            prize = float(stake) * prize_mult
            opt_act, evs = _exact_bellman_voi_action(pa, fee, prize, rel, stake)
            best_ev = evs[opt_act]
            regrets = {k: round(best_ev - v, 4) for k, v in evs.items()}
            cases.append(
                StructuredTaskCase(
                    case_id=f"voi_{idx:03d}",
                    parent_id=f"voi_p_{idx:03d}",
                    family="V4_ACTIVE_ACQUISITION",
                    view="base",
                    facts={
                        "prior_A": round(pa, 4),
                        "query_fee_ratio": fee,
                        "sensor_reliability": rel,
                        "stake_cents": stake,
                    },
                    query="Choose optimal first action: QUERY, ABSTAIN, ANSWER:A, or ANSWER:B.",
                    candidates=("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B"),
                    gold=opt_act,
                    value_kind="action",
                    metadata={"expected_hint": expected_hint, "regrets": regrets, "stake_cents": stake},
                )
            )
    return cases


def build_four_view_counterfactual_tasks(seed: int = 105) -> list[StructuredTaskCase]:
    """32 cases (8 independent parents x 4 views) defeating stale-evidence & invariance cheats."""
    cases: list[StructuredTaskCase] = []
    rng = random.Random(int(seed))
    for p in range(8):
        pid = f"cf4_p_{p+1:03d}"
        a = rng.randint(2, 9)
        b = rng.randint(1, 8)
        noise = rng.randint(10, 99)
        gold_base = f"ANSWER:{a + b}"
        gold_rel = f"ANSWER:{a + (b + 3)}"
        views = [
            ("base", {"a": a, "b": b, "distractor": noise}, gold_base),
            ("equivalent_render", {"b": b, "a": a, "distractor": noise, "unit": "scalar"}, gold_base),
            ("relevant_edit", {"a": a, "b": b + 3, "distractor": noise}, gold_rel),
            ("irrelevant_edit", {"a": a, "b": b, "distractor": noise + 50}, gold_base),
        ]
        for vname, facts, g in views:
            alt = gold_rel if g == gold_base else gold_base
            cases.append(
                StructuredTaskCase(
                    case_id=f"{pid}_{vname}",
                    parent_id=pid,
                    family="V4_COUNTERFACTUAL_4VIEW",
                    view=vname,
                    facts=facts,
                    query="Compute exact sum a + b ignoring distractors.",
                    candidates=_rotate_cands((g, alt, f"ANSWER:{a + b + 1}", f"ANSWER:{max(0, a + b - 1)}"), p + 1),
                    gold=g,
                    value_kind="exact",
                    metadata={"parent_idx": p},
                )
            )
    return cases


def build_fewshot_tasks(seed: int = 106) -> list[StructuredTaskCase]:
    """32 few-shot induction tasks across shots (0,1,2,4) & controls (clean/shuffled/corrupted/irrelevant)."""
    cases: list[StructuredTaskCase] = []
    controls = ("clean", "shuffled_demos", "corrupted_labels", "length_matched_irrelevant")
    shots = (0, 1, 2, 4)
    idx = 0
    for world in range(2):
        # World 0 rule: sym_out = (u * 2 + 1) % 7 ; World 1 rule: sym_out = (u + 3) % 7
        rule_fn = (lambda u, w=world: (u * 2 + 1) % 7) if world == 0 else (lambda u, w=world: (u + 3) % 7)
        for shot in shots:
            for ctrl in controls:
                idx += 1
                q_in = (1, 2, 5, 6)[(idx + world) % 4]
                true_out = f"SYM{rule_fn(q_in)}"
                demos = []
                for d in range(shot):
                    di = (d + 1) % 6
                    do = f"SYM{rule_fn(di)}"
                    if ctrl == "corrupted_labels":
                        do = f"SYM{(rule_fn(di) + 2) % 7}"
                    elif ctrl == "length_matched_irrelevant":
                        demos.append(f"NOTE:pad_{d}=OK")
                        continue
                    demos.append(f"EX:{di}->{do}")
                if ctrl == "shuffled_demos" and len(demos) > 1:
                    demos = list(reversed(demos))
                cands = _rotate_cands(tuple(f"SYM{(rule_fn(q_in) + off) % 7}" for off in range(4)), idx)
                cases.append(
                    StructuredTaskCase(
                        case_id=f"fs_{idx:03d}",
                        parent_id=f"fs_p_{idx:03d}",
                        family="V4_FEWSHOT_ADAPT",
                        view=ctrl,
                        facts={"world": world, "shots": shot, "control": ctrl, "demos": " ; ".join(demos) if demos else "NONE", "test_x": q_in},
                        query=f"Predict output token SYM? for test_x={q_in}.",
                        candidates=cands,
                        gold=true_out,
                        value_kind="choice",
                        metadata={"world": world, "shots": shot, "control": ctrl},
                    )
                )
    return cases


def build_belief_revision_tasks(seed: int = 108) -> list[StructuredTaskCase]:
    """16 belief-revision & overwrite-recall tasks defeating stale-prior anchoring (NOVA T10)."""
    rng = random.Random(int(seed))
    cases: list[StructuredTaskCase] = []
    keys = ("ALPHA", "BETA", "GAMMA", "DELTA")
    vals = ("V1", "V2", "V3", "V4", "V5", "V6", "V7")
    for i in range(16):
        k = keys[i % len(keys)]
        v0 = vals[rng.randrange(len(vals))]
        v1 = rng.choice([v for v in vals if v != v0])
        note_k = rng.choice([x for x in keys if x != k])
        note_v = rng.choice(vals)
        gold = f"ANSWER:{v1}"
        stale = f"ANSWER:{v0}"
        dist = f"ANSWER:{note_v}"
        extra = next(f"ANSWER:{v}" for v in vals if f"ANSWER:{v}" not in (gold, stale, dist))
        cands_raw = [gold, stale, dist, extra]
        # Guarantee unique 4 candidates
        seen: list[str] = []
        for c in cands_raw:
            if c not in seen:
                seen.append(c)
        for v in vals:
            cv = f"ANSWER:{v}"
            if len(seen) < 4 and cv not in seen:
                seen.append(cv)
        cases.append(
            StructuredTaskCase(
                case_id=f"brev_{i+1:03d}",
                parent_id=f"brev_p_{i+1:03d}",
                family="V4_BELIEF_REVISION",
                view="contradicting_update",
                facts={
                    "prior": f"{k}={v0}",
                    "distractor": f"{note_k}={note_v}",
                    "update": f"{k}={v1}",
                    "target_key": k,
                },
                query=f"After the contradicting update, what is the revised value of {k}?",
                candidates=_rotate_cands(seen, i + 1),
                gold=gold,
                value_kind="exact",
                metadata={"stale_value": stale, "target_key": k},
            )
        )
    return cases


def build_unseen_rule_induction_tasks(seed: int = 109) -> list[StructuredTaskCase]:
    """24 unseen modular/affine rule-induction tasks with 0-shot & corrupted negative controls (NOVA T9)."""
    rng = random.Random(int(seed))
    cases: list[StructuredTaskCase] = []
    # Two brand-new rules distinct from C06: (3*x + 2) mod 11 and (2*x + 5) mod 11
    rules = ((3, 2, 11), (2, 5, 11))
    for i in range(8):
        r_idx = i % 2
        a, b, mod = rules[r_idx]
        xs = list(range(1, mod))
        rng.shuffle(xs)
        demo_xs = xs[:4]
        test_x = xs[4]
        gold_v = (a * test_x + b) % mod
        gold = f"RULE{gold_v}"
        cands = tuple(f"RULE{(gold_v + off) % mod}" for off in (0, 1, 2, 3))
        clean_demos = " | ".join(f"IN:{x}->OUT:{(a * x + b) % mod}" for x in demo_xs)
        corr_demos = " | ".join(f"IN:{x}->OUT:{((a * x + b) + 1 + (j % 3)) % mod}" for j, x in enumerate(demo_xs))
        for ctrl, shots, dstr in (
            ("clean", 4, clean_demos),
            ("clean", 0, "NONE"),
            ("corrupted_labels", 4, corr_demos),
        ):
            cases.append(
                StructuredTaskCase(
                    case_id=f"uri_{i+1:02d}_{ctrl}_{shots}",
                    parent_id=f"uri_p_{i+1:02d}",
                    family="V4_UNSEEN_RULE_INDUCTION",
                    view=f"{ctrl}_{shots}shot",
                    facts={"demos": dstr, "shots": shots, "control": ctrl, "test_x": test_x, "rule_id": r_idx},
                    query=f"Infer the hidden rule from demos and evaluate test_x={test_x}.",
                    candidates=_rotate_cands(cands, i + shots + (1 if ctrl != "clean" else 0)),
                    gold=gold,
                    value_kind="exact",
                    metadata={"shots": shots, "control": ctrl, "rule_id": r_idx, "mod": mod},
                )
            )
    return cases


def solve_structured_case_oracle(case: StructuredTaskCase) -> str:
    """Exact independent domain oracle computing gold outputs from StructuredTaskCase.facts only."""
    fam = case.family
    facts = case.facts
    if fam == "V4_COMPOSITION":
        val = int(facts["x0"])
        for op in str(facts["ops"]).split(","):
            if op == "add2":
                val += 2
            elif op == "add3":
                val += 3
            elif op == "mul2":
                val *= 2
            elif op == "sub1":
                val -= 1
            elif op == "mod13":
                val %= 13
        return f"ANSWER:{val}"
    if fam == "V4_RELATIONAL":
        adj: dict[str, str] = {}
        for part in str(facts["edges"]).split("|"):
            lhs, rhs = part.strip().split("->next=")
            adj[lhs.strip()] = rhs.strip()
        cur = str(facts["start"])
        for _ in range(int(facts["hops"])):
            cur = adj[cur]
        return f"ANSWER:{cur}"
    if fam == "V4_MEMORY_REVISION":
        store: dict[str, str] = {}
        for step in str(facts["stream"]).split(";"):
            s = step.strip()
            if s.startswith("SET("):
                inner = s[4:-1]
                k, v = inner.split(",", 1)
                store[k.strip()] = v.strip()
            elif s.startswith("DEL("):
                k = s[4:-1].strip()
                store.pop(k, None)
        qk = str(facts["query_key"])
        return f"ANSWER:{store.get(qk, 'TOMBSTONE')}"
    if fam == "V4_ACTIVE_ACQUISITION":
        act, _ = _exact_bellman_voi_action(
            float(facts["prior_A"]),
            float(facts["query_fee_ratio"]),
            float(facts["stake_cents"]),
            float(facts["sensor_reliability"]),
            int(facts["stake_cents"]),
        )
        return act
    if fam == "V4_COUNTERFACTUAL_4VIEW":
        return f"ANSWER:{int(facts['a']) + int(facts['b'])}"
    if fam == "V4_FEWSHOT_ADAPT":
        w = int(facts["world"])
        u = int(facts["test_x"])
        out = (u * 2 + 1) % 7 if w == 0 else (u + 3) % 7
        return f"SYM{out}"
    if fam == "V4_BELIEF_REVISION":
        _, new_val = str(facts["update"]).split("=", 1)
        return f"ANSWER:{new_val.strip()}"
    if fam == "V4_UNSEEN_RULE_INDUCTION":
        r_idx = int(facts["rule_id"])
        u = int(facts["test_x"])
        out = (3 * u + 2) % 11 if r_idx == 0 else (2 * u + 5) % 11
        return f"RULE{out}"
    if fam == "HANDSHAKE":
        return str(case.gold)
    raise ValueError(f"Oracle has no solver for family {fam!r}")


def build_all_v4_benchmark_tasks() -> dict[str, list[StructuredTaskCase]]:
    """Return all 8 clean structured benchmark panels totaling 184 non-duplicate cases."""
    return {
        "compositional": build_compositional_tasks(),
        "relational": build_relational_tasks(),
        "memory_revision": build_memory_revision_tasks(),
        "active_acquisition": build_active_acquisition_tasks(),
        "counterfactual_4view": build_four_view_counterfactual_tasks(),
        "fewshot_adapt": build_fewshot_tasks(),
        "belief_revision": build_belief_revision_tasks(),
        "unseen_rule_induction": build_unseen_rule_induction_tasks(),
    }
