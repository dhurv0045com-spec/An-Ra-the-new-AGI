"""Independent dual-interpreter benchmark worlds, exhaustive tiny-world enumeration, and V9.5 panels."""

from __future__ import annotations

import random
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from gauntlet.v95.schema import CanonicalCase, EvalTrack, InputPrivilege

# ---------------------------------------------------------------------------
# Dual independent interpreters (A: direct functional, B: explicit transition table)
# ---------------------------------------------------------------------------


def interpret_affine_a(x: int, ops: Sequence[tuple[int, int]], mod: int) -> tuple[str, tuple[str, ...]]:
    """Interpreter A: direct scalar modular arithmetic."""
    cur = int(x) % mod
    trace: list[str] = []
    for a, b in ops:
        cur = (a * cur + b) % mod
        trace.append(str(cur))
    return str(cur), tuple(trace)


def interpret_affine_b(x: int, ops: Sequence[tuple[int, int]], mod: int) -> tuple[str, tuple[str, ...]]:
    """Interpreter B: explicit permutation/lookup table execution."""
    state = int(x) % mod
    trace: list[str] = []
    for a, b in ops:
        table = {u: (u * a + b) % mod for u in range(mod)}
        state = table[state]
        trace.append(str(state))
    return str(state), tuple(trace)


def interpret_registers_a(initial: Sequence[int], instrs: Sequence[tuple[str, int, int]], mod: int) -> tuple[str, tuple[str, ...]]:
    """Interpreter A: mutable register list."""
    regs = [int(v) % mod for v in initial]
    trace: list[str] = []
    for op, dst, src in instrs:
        if op == "INC":
            if regs[dst] == -1:
                raise ValueError(f"Cannot INC tombstoned register {dst}")
            regs[dst] = (regs[dst] + 1) % mod
        elif op == "ADD":
            if regs[dst] == -1 or regs[src] == -1:
                raise ValueError(f"Cannot ADD tombstoned register ({dst}, {src})")
            regs[dst] = (regs[dst] + regs[src]) % mod
        elif op == "COPY":
            if regs[src] == -1:
                raise ValueError(f"Cannot COPY from tombstoned register {src}")
            regs[dst] = regs[src]
        elif op == "MUL2":
            if regs[dst] == -1:
                raise ValueError(f"Cannot MUL2 tombstoned register {dst}")
            regs[dst] = (regs[dst] * 2) % mod
        elif op == "DEL":
            regs[dst] = -1  # tombstone sentinel
        else:
            raise ValueError(f"Unknown register op {op!r}")
        trace.append(",".join(str(v) for v in regs))
    return ",".join(str(v) for v in regs), tuple(trace)


def interpret_registers_b(initial: Sequence[int], instrs: Sequence[tuple[str, int, int]], mod: int) -> tuple[str, tuple[str, ...]]:
    """Interpreter B: pure immutable dict state snapshots."""
    state: dict[int, int] = {i: int(v) % mod for i, v in enumerate(initial)}
    n = len(initial)
    trace: list[str] = []
    for op, dst, src in instrs:
        nxt = dict(state)
        if op == "INC":
            if state[dst] == -1:
                raise ValueError(f"Cannot INC tombstoned register {dst}")
            nxt[dst] = (state[dst] + 1) % mod
        elif op == "ADD":
            if state[dst] == -1 or state[src] == -1:
                raise ValueError(f"Cannot ADD tombstoned register ({dst}, {src})")
            nxt[dst] = (state[dst] + state[src]) % mod
        elif op == "COPY":
            if state[src] == -1:
                raise ValueError(f"Cannot COPY from tombstoned register {src}")
            nxt[dst] = state[src]
        elif op == "MUL2":
            if state[dst] == -1:
                raise ValueError(f"Cannot MUL2 tombstoned register {dst}")
            nxt[dst] = (state[dst] * 2) % mod
        elif op == "DEL":
            nxt[dst] = -1
        else:
            raise ValueError(f"Unknown register op {op!r}")
        state = nxt
        trace.append(",".join(str(state[i]) for i in range(n)))
    return ",".join(str(state[i]) for i in range(n)), tuple(trace)


def interpret_graph_a(edges: Sequence[tuple[str, str]], start: str, hops: int) -> tuple[str, tuple[str, ...]]:
    """Interpreter A: adjacency dictionary walk."""
    adj = {u: v for u, v in edges}
    cur = start
    trace: list[str] = []
    for _ in range(hops):
        cur = adj[cur]
        trace.append(cur)
    return cur, tuple(trace)


def interpret_graph_b(edges: Sequence[tuple[str, str]], start: str, hops: int) -> tuple[str, tuple[str, ...]]:
    """Interpreter B: linear edge-scan walk."""
    cur = start
    trace: list[str] = []
    for _ in range(hops):
        matches = [v for u, v in edges if u == cur]
        if len(matches) != 1:
            raise ValueError(f"Non-deterministic edge from {cur!r}: {matches}")
        cur = matches[0]
        trace.append(cur)
    return cur, tuple(trace)


def exact_decision_q_values(p_a: float, reward_cents: int, outside_cents: int, fee_cents: int) -> dict[str, float]:
    """Exact rational expected payoffs (cents) for {QUERY, ABSTAIN, ANSWER:A, ANSWER:B}."""
    p = Fraction(round(float(p_a) * 10_000), 10_000)
    r = Fraction(int(reward_cents))
    o = Fraction(int(outside_cents))
    f = Fraction(int(fee_cents))
    return {
        "QUERY": float(r - f),
        "ABSTAIN": float(o),
        "ANSWER:A": float((2 * p - 1) * r),
        "ANSWER:B": float((1 - 2 * p) * r),
    }


def _check_dual(res_a: tuple[str, tuple[str, ...]], res_b: tuple[str, tuple[str, ...]], label: str) -> tuple[str, tuple[str, ...]]:
    if res_a != res_b:
        raise AssertionError(f"Dual interpreter mismatch on {label}: A={res_a} != B={res_b}")
    return res_a


# ---------------------------------------------------------------------------
# Exhaustive tiny-world enumeration (identifiability proof by construction)
# ---------------------------------------------------------------------------


def enumerate_affine_mod_p_world(demos: Sequence[tuple[int, int]], query_x: int, p: int = 5) -> dict[str, Any]:
    """Exhaustively enumerate all affine rules (a*x+b)%p (a!=0) consistent with demos."""
    consistent_rules: list[tuple[int, int]] = []
    for a in range(1, p):
        for b in range(p):
            if all((a * x + b) % p == (y % p) for x, y in demos):
                consistent_rules.append((a, b))
    possible_outputs = sorted({str((a * query_x + b) % p) for a, b in consistent_rules})
    return {
        "mod": p,
        "demos": list(demos),
        "query_x": query_x,
        "consistent_rules": consistent_rules,
        "possible_outputs": possible_outputs,
        "identifiable": len(possible_outputs) == 1,
    }


def _render_stream(tokens: Sequence[str], style: str) -> str:
    if style == "pipe":
        return " | ".join(tokens)
    if style == "semi":
        return " ; ".join(tokens)
    if style == "padded":
        return "  " + "   ,   ".join(tokens) + "  "
    if style == "newline":
        return "\n".join(tokens)
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Canonical V9.5 Panel Generator (grouped by parent_id across splits)
# ---------------------------------------------------------------------------


def build_v95_benchmark_suite(
    *,
    seed: int = 95001,
    include_sealed: bool = False,
) -> list[CanonicalCase]:
    """Build all V9.5 evaluation scenarios + A13 & BILLION regression fixtures.

    Related variants share parent_id and split strictly. Hidden fields never enter public_input.
    """
    rng = random.Random(seed)
    cases: list[CanonicalCase] = []

    def _add(c: CanonicalCase) -> None:
        if c.split == "sealed_confirm" and not include_sealed:
            return
        cases.append(c)

    # 1. Unseen rule families (mod 11 & mod 13, outside mod-7 training) + order-sensitive + causal/invariant variants
    for idx in range(4):
        mod = 11 if idx % 2 == 0 else 13
        x0 = rng.randint(1, mod - 2)
        f = (2 + idx, 3 + idx)
        g = (3, 1 + idx)
        ops_fg = [f, g]
        ops_gf = [g, f]
        ans_fg, tr_fg = _check_dual(interpret_affine_a(x0, ops_fg, mod), interpret_affine_b(x0, ops_fg, mod), f"unseen_{idx}_fg")
        ans_gf, tr_gf = _check_dual(interpret_affine_a(x0, ops_gf, mod), interpret_affine_b(x0, ops_gf, mod), f"unseen_{idx}_gf")
        # Guarantee order-sensitivity
        if ans_fg == ans_gf:
            g = (g[0] + 1, g[1] + 2)
            ops_fg, ops_gf = [f, g], [g, f]
            ans_fg, tr_fg = _check_dual(interpret_affine_a(x0, ops_fg, mod), interpret_affine_b(x0, ops_fg, mod), f"unseen_{idx}_fg2")
            ans_gf, tr_gf = _check_dual(interpret_affine_a(x0, ops_gf, mod), interpret_affine_b(x0, ops_gf, mod), f"unseen_{idx}_gf2")
        pid = f"v95_unseen_p{idx}"
        split = "fresh_eval" if idx < 3 else "public_dev"
        base_toks = [f"MOD={mod}", f"X={x0}", f"OP1=({f[0]}x+{f[1]})", f"OP2=({g[0]}x+{g[1]})"]
        _add(CanonicalCase(
            case_id=f"{pid}_base", parent_id=pid, variant_id="base", world_id=f"w_mod{mod}_{idx}",
            family="unseen_rule_family", track=EvalTrack.PARSED_STATE_UPDATE,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="pipe",
            public_input={"text": _render_stream(base_toks, "pipe"), "mod": mod, "x": x0, "ops": [list(f), list(g)]},
            semantic_program={"kind": "affine_chain", "mod": mod, "x": x0, "ops": [list(f), list(g)]},
            changed_variable=None, expected_relation="base", gold_answer=ans_fg, gold_trace=tr_fg,
            depth=2, split=split,
        ))
        _add(CanonicalCase(
            case_id=f"{pid}_order_swap", parent_id=pid, variant_id="order_swap", world_id=f"w_mod{mod}_{idx}",
            family="order_sensitive_composition", track=EvalTrack.PARSED_STATE_UPDATE,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="pipe",
            public_input={"text": _render_stream([f"MOD={mod}", f"X={x0}", f"OP1=({g[0]}x+{g[1]})", f"OP2=({f[0]}x+{f[1]})"], "pipe"), "mod": mod, "x": x0, "ops": [list(g), list(f)]},
            semantic_program={"kind": "affine_chain", "mod": mod, "x": x0, "ops": [list(g), list(f)]},
            changed_variable="op_order", expected_relation="must_change", gold_answer=ans_gf, gold_trace=tr_gf,
            depth=2, split=split,
        ))
        # Delimiter + padding shift (invariant!)
        _add(CanonicalCase(
            case_id=f"{pid}_delim_pad", parent_id=pid, variant_id="delim_pad", world_id=f"w_mod{mod}_{idx}",
            family="delimiter_padding_shifts", track=EvalTrack.RAW_TOKENS,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="padded",
            public_input={"text": _render_stream(base_toks + ["PAD=0"], "padded"), "mod": mod, "x": x0, "ops": [list(f), list(g)]},
            semantic_program={"kind": "affine_chain", "mod": mod, "x": x0, "ops": [list(f), list(g)]},
            changed_variable="delimiter_padding", expected_relation="invariant", gold_answer=ans_fg, gold_trace=tr_fg,
            depth=2, split=split,
        ))
        # Irrelevant suffix (invariant!)
        _add(CanonicalCase(
            case_id=f"{pid}_irrel_suffix", parent_id=pid, variant_id="irrel_suffix", world_id=f"w_mod{mod}_{idx}",
            family="irrelevant_suffix", track=EvalTrack.RAW_TOKENS,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="semi",
            public_input={"text": _render_stream(base_toks + ["NOTE:UNUSED=99"], "semi"), "mod": mod, "x": x0, "ops": [list(f), list(g)]},
            semantic_program={"kind": "affine_chain", "mod": mod, "x": x0, "ops": [list(f), list(g)]},
            changed_variable="irrelevant_suffix", expected_relation="invariant", gold_answer=ans_fg, gold_trace=tr_fg,
            depth=2, split=split,
        ))

    # 2. Missing-but-identifiable transitions + remapped symbols (sufficient demos) + reversed demo order
    sym_sets = [("ALPHA", "BETA", "GAMMA", "DELTA", "EPS"), ("K0", "K1", "K2", "K3", "K4")]
    for idx in range(3):
        p = 5
        a, b = 1 + ((idx + 1) % (p - 1)), (idx + 2) % p
        demos = [(0, b % p), (1, (a + b) % p)]
        qx = (2 + idx) % p
        enum = enumerate_affine_mod_p_world(demos, qx, p=p)
        assert enum["identifiable"], f"Expected identifiable demos: {enum}"
        ans = enum["possible_outputs"][0]
        syms = sym_sets[idx % len(sym_sets)]
        pid = f"v95_remap_p{idx}"
        split = "fresh_eval"
        demo_txt = f"EX({syms[demos[0][0]]}->{syms[demos[0][1]]}); EX({syms[demos[1][0]]}->{syms[demos[1][1]]}); Q({syms[qx]})"
        rev_demo_txt = f"EX({syms[demos[1][0]]}->{syms[demos[1][1]]}); EX({syms[demos[0][0]]}->{syms[demos[0][1]]}); Q({syms[qx]})"
        _add(CanonicalCase(
            case_id=f"{pid}_remap", parent_id=pid, variant_id="remapped", world_id=f"w_aff5_{idx}",
            family="missing_identifiable_transitions", track=EvalTrack.REMAPPED_SYMBOLS_SUFFICIENT,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="symbolic_remap",
            public_input={"text": demo_txt, "mod": p, "demos": [list(d) for d in demos], "query_x": qx, "symbols": list(syms)},
            semantic_program={"kind": "affine_infer", "mod": p, "demos": [list(d) for d in demos], "query_x": qx},
            changed_variable=None, expected_relation="base", gold_answer=ans, gold_trace=(ans,),
            depth=2, split=split,
        ))
        _add(CanonicalCase(
            case_id=f"{pid}_rev_demos", parent_id=pid, variant_id="reversed_demos", world_id=f"w_aff5_{idx}",
            family="reversed_task_order", track=EvalTrack.REMAPPED_SYMBOLS_SUFFICIENT,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="symbolic_remap",
            public_input={"text": rev_demo_txt, "mod": p, "demos": [list(d) for d in reversed(demos)], "query_x": qx, "symbols": list(syms)},
            semantic_program={"kind": "affine_infer", "mod": p, "demos": [list(d) for d in demos], "query_x": qx},
            changed_variable="demo_order", expected_relation="invariant", gold_answer=ans, gold_trace=(ans,),
            depth=2, split=split,
        ))

    # 3. Ambiguous demonstrations (exhaustive enumeration proves >1 consistent rule -> ABSTAIN)
    for idx in range(3):
        p = 5
        single_demo = [(1, (idx + 2) % p)]
        qx = (3 + idx) % p
        enum = enumerate_affine_mod_p_world(single_demo, qx, p=p)
        assert not enum["identifiable"] and len(enum["possible_outputs"]) > 1
        pid = f"v95_ambig_p{idx}"
        _add(CanonicalCase(
            case_id=f"{pid}_ambig", parent_id=pid, variant_id="single_demo", world_id=f"w_ambig_{idx}",
            family="abstention_and_query_cost", track=EvalTrack.AMBIGUOUS_DEMOS,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="symbolic_ambig",
            public_input={"text": f"MOD={p} EX({single_demo[0][0]}->{single_demo[0][1]}) Q({qx})", "mod": p, "demos": [list(single_demo[0])], "query_x": qx},
            semantic_program={"kind": "affine_infer", "mod": p, "demos": [list(single_demo[0])], "query_x": qx},
            changed_variable="removed_demo", expected_relation="unidentifiable",
            gold_answer="ABSTAIN", gold_trace=("ABSTAIN",),
            depth=1, split="fresh_eval",
            allowed_answers=("ABSTAIN", "QUERY"),
        ))

    # 4. Length ladder (4, 8, 12, 16, 24, 32) on register execution + memory interference + causal change
    for L in (4, 8, 12, 16, 24, 32):
        init = [1, 2, 3, 4]
        mod = 13
        op_cycle = [("INC", 0, 0), ("ADD", 1, 0), ("MUL2", 2, 2), ("COPY", 3, 1), ("ADD", 0, 2), ("INC", 3, 3)]
        instrs = [op_cycle[(i + L) % len(op_cycle)] for i in range(L)]
        ans, tr = _check_dual(interpret_registers_a(init, instrs, mod), interpret_registers_b(init, instrs, mod), f"len_{L}")
        pid = f"v95_len_{L:02d}"
        _add(CanonicalCase(
            case_id=f"{pid}_base", parent_id=pid, variant_id="base", world_id=f"w_reg_len_{L}",
            family=f"length_{L}", track=EvalTrack.REGISTER_EXECUTION,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="register_stream",
            public_input={"init": init, "instrs": [list(x) for x in instrs], "mod": mod, "length": L},
            semantic_program={"kind": "register_exec", "init": init, "instrs": [list(x) for x in instrs], "mod": mod},
            changed_variable=None, expected_relation="base", gold_answer=ans, gold_trace=tr,
            depth=L, split="fresh_eval", metadata={"length": L},
        ))
        # Causal change: flip initial r0 so output genuinely changes
        init_cf = [(init[0] + 5) % mod] + init[1:]
        ans_cf, tr_cf = _check_dual(interpret_registers_a(init_cf, instrs, mod), interpret_registers_b(init_cf, instrs, mod), f"len_{L}_cf")
        if ans_cf != ans:
            _add(CanonicalCase(
                case_id=f"{pid}_causal_edit", parent_id=pid, variant_id="causal_edit", world_id=f"w_reg_len_{L}",
                family="causal_change", track=EvalTrack.REGISTER_EXECUTION,
                input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="register_stream",
                public_input={"init": init_cf, "instrs": [list(x) for x in instrs], "mod": mod, "length": L},
                semantic_program={"kind": "register_exec", "init": init_cf, "instrs": [list(x) for x in instrs], "mod": mod},
                changed_variable="init_r0", expected_relation="must_change", gold_answer=ans_cf, gold_trace=tr_cf,
                depth=L, split="fresh_eval", metadata={"length": L},
            ))

    # 5. Memory interference (overwrite + tombstone DEL + distractor)
    for idx in range(3):
        init = [3 + idx, 5, 2, 1]
        instrs = [("ADD", 0, 1), ("MUL2", 2, 2), ("DEL", 0, 0), ("COPY", 3, 2)]
        ans, tr = _check_dual(interpret_registers_a(init, instrs, 13), interpret_registers_b(init, instrs, 13), f"mem_{idx}")
        pid = f"v95_mem_p{idx}"
        _add(CanonicalCase(
            case_id=f"{pid}_base", parent_id=pid, variant_id="tombstone", world_id=f"w_mem_{idx}",
            family="memory_interference", track=EvalTrack.REGISTER_EXECUTION,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="register_stream",
            public_input={"init": init, "instrs": [list(x) for x in instrs], "mod": 13},
            semantic_program={"kind": "register_exec", "init": init, "instrs": [list(x) for x in instrs], "mod": 13},
            changed_variable=None, expected_relation="base", gold_answer=ans, gold_trace=tr,
            depth=4, split="fresh_eval",
        ))

    # 6. Graph execution (shuffled directed multi-hop walk)
    nodes = ["N0", "N1", "N2", "N3", "N4", "N5"]
    for idx in range(4):
        perm = list(nodes)
        rng.shuffle(perm)
        hops = 2 + (idx % 3)
        edges = [(perm[k], perm[k + 1]) for k in range(hops)]
        distractor = (perm[-2], perm[-1])
        all_edges = edges + [distractor]
        rng.shuffle(all_edges)
        ans, tr = _check_dual(interpret_graph_a(all_edges, perm[0], hops), interpret_graph_b(all_edges, perm[0], hops), f"graph_{idx}")
        pid = f"v95_graph_p{idx}"
        _add(CanonicalCase(
            case_id=f"{pid}_base", parent_id=pid, variant_id="shuffled", world_id=f"w_graph_{idx}",
            family="graph_execution", track=EvalTrack.GRAPH_EXECUTION,
            input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="edge_list",
            public_input={"edges": [list(e) for e in all_edges], "start": perm[0], "hops": hops},
            semantic_program={"kind": "graph_walk", "edges": [list(e) for e in all_edges], "start": perm[0], "hops": hops},
            changed_variable=None, expected_relation="base", gold_answer=ans, gold_trace=tr,
            depth=hops, split="fresh_eval",
        ))

    # 7. Decision utility (threshold flips + abstention & query costs with exact rational cents regret)
    decision_specs = [
        ("v95_dec_p0", 0.62, 180, 10, 12, 85),   # low fee -> QUERY vs high fee -> ANSWER:A
        ("v95_dec_p1", 0.52, 220, 45, 20, 240),  # low fee -> QUERY vs high fee -> ABSTAIN
        ("v95_dec_p2", 0.20, 150, 15, 10, 100),  # low fee -> QUERY vs high fee -> ANSWER:B
    ]
    for pid, p_a, reward_c, outside_c, fee_lo, fee_hi in decision_specs:
        for leg, fee_c, rel in (("low_fee", fee_lo, "base"), ("high_fee", fee_hi, "must_change")):
            qv = exact_decision_q_values(p_a, reward_c, outside_c, fee_c)
            gold = max(qv, key=lambda k: qv[k])
            _add(CanonicalCase(
                case_id=f"{pid}_{leg}", parent_id=pid, variant_id=leg, world_id=f"w_dec_{pid}",
                family="threshold_flips", track=EvalTrack.DECISION_UTILITY,
                input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="decision_kv",
                public_input={"p_a": p_a, "reward_cents": reward_c, "outside_cents": outside_c, "fee_cents": fee_c},
                semantic_program={"kind": "voi_decision", "p_a": p_a, "reward_cents": reward_c, "outside_cents": outside_c, "fee_cents": fee_c},
                changed_variable="fee_cents" if leg == "high_fee" else None,
                expected_relation=rel, gold_answer=gold, gold_trace=(gold,),
                depth=1, split="fresh_eval", metadata={"q_values": qv, "seed_tag": "original_decision_task"},
            ))

    # 8. Adaptive inference track (explicitly separated, optional compute policy)
    _add(CanonicalCase(
        case_id="v95_adapt_01", parent_id="v95_adapt_p0", variant_id="base", world_id="w_adapt_0",
        family="adaptive_compute_policy", track=EvalTrack.ADAPTIVE_INFERENCE,
        input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="adaptive_kv",
        public_input={"difficulty": "high", "budget_steps": 4, "uncertainty": 0.85},
        semantic_program={"kind": "adaptive_policy", "difficulty": "high"},
        changed_variable=None, expected_relation="base", gold_answer="CONTINUE", gold_trace=("CONTINUE",),
        depth=1, split="fresh_eval",
    ))

    # 9. Regression fixtures: A13 overlap/non-identifiability + V9.4 BILLION prefix collapse
    _add(CanonicalCase(
        case_id="reg_a13_overlap_01", parent_id="reg_a13", variant_id="w0_unidentifiable", world_id="w_reg_a13",
        family="regression_a13_overlap", track=EvalTrack.AMBIGUOUS_DEMOS,
        input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="price_w0",
        public_input={"w": 0, "f": 45, "note": "All reconstructed A13 training rows had w=0 (u*0+f=f)."},
        semantic_program={"kind": "a13_price_identifiability", "w": 0, "f": 45},
        changed_variable=None, expected_relation="unidentifiable", gold_answer="ABSTAIN", gold_trace=("ABSTAIN",),
        depth=1, split="regression", allowed_answers=("ABSTAIN", "QUERY"),
        metadata={"historical_incident": "X9A_A13_OVERLAP_AND_W0_NON_IDENTIFIABILITY"},
    ))
    b_ans, b_tr = _check_dual(
        interpret_registers_a([1, 2, 3, 4], [("INC", 0, 0)] * 16, 13),
        interpret_registers_b([1, 2, 3, 4], [("INC", 0, 0)] * 16, 13),
        "reg_billion_len12_vs_16",
    )
    _add(CanonicalCase(
        case_id="reg_billion_len12_vs_16", parent_id="reg_billion", variant_id="len16_first_step", world_id="w_reg_billion",
        family="regression_billion_prefix_collapse", track=EvalTrack.REGISTER_EXECUTION,
        input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="register_stream",
        public_input={"init": [1, 2, 3, 4], "instrs": [["INC", 0, 0]] * 16, "mod": 13, "length": 16},
        semantic_program={"kind": "register_exec", "init": [1, 2, 3, 4], "instrs": [["INC", 0, 0]] * 16, "mod": 13},
        changed_variable="length_12_to_16", expected_relation="must_change",
        gold_answer=b_ans,
        gold_trace=b_tr,
        depth=16, split="regression",
        metadata={"historical_incident": "V94_BILLION_LENGTH_12_COLLAPSE"},
    ))

    # 10. Sealed independent confirmation panel (private seed epoch 995_001)
    if include_sealed:
        srng = random.Random(995_001)
        for i in range(4):
            mod = 13
            x0 = srng.randint(1, 10)
            ops = [(3, 2 + i), (2, 1)]
            ans, tr = _check_dual(interpret_affine_a(x0, ops, mod), interpret_affine_b(x0, ops, mod), f"sealed_{i}")
            pid = f"v95_sealed_p{i}"
            cases.append(CanonicalCase(
                case_id=f"{pid}_c", parent_id=pid, variant_id="sealed", world_id=f"w_sealed_{i}",
                family="sealed_unseen_algebra", track=EvalTrack.PARSED_STATE_UPDATE,
                input_privilege=InputPrivilege.TOOL_FREE_FROZEN, rendering="pipe",
                public_input={"text": _render_stream([f"MOD={mod}", f"X={x0}", f"OP1=({ops[0][0]}x+{ops[0][1]})", f"OP2=({ops[1][0]}x+{ops[1][1]})"], "pipe"), "mod": mod, "x": x0, "ops": [list(o) for o in ops]},
                semantic_program={"kind": "affine_chain", "mod": mod, "x": x0, "ops": [list(o) for o in ops]},
                changed_variable=None, expected_relation="base", gold_answer=ans, gold_trace=tr,
                depth=2, split="sealed_confirm",
            ))

    return cases


def solve_case_oracle_b(case: CanonicalCase) -> tuple[str, tuple[str, ...]]:
    """Independent reference oracle using Interpreter B + exhaustive enumeration + rational Bellman."""
    prog = case.semantic_program
    kind = prog.get("kind")
    if kind == "affine_chain":
        return interpret_affine_b(int(prog["x"]), [tuple(o) for o in prog["ops"]], int(prog["mod"]))
    if kind == "affine_infer":
        enum = enumerate_affine_mod_p_world([tuple(d) for d in prog["demos"]], int(prog["query_x"]), p=int(prog["mod"]))
        if enum["identifiable"]:
            ans = enum["possible_outputs"][0]
            return ans, (ans,)
        return "ABSTAIN", ("ABSTAIN",)
    if kind == "register_exec":
        return interpret_registers_b(prog["init"], [tuple(i) for i in prog["instrs"]], int(prog["mod"]))
    if kind == "graph_walk":
        return interpret_graph_b([tuple(e) for e in prog["edges"]], str(prog["start"]), int(prog["hops"]))
    if kind == "voi_decision":
        qv = exact_decision_q_values(float(prog["p_a"]), int(prog["reward_cents"]), int(prog["outside_cents"]), int(prog["fee_cents"]))
        ans = max(qv, key=lambda k: qv[k])
        return ans, (ans,)
    if kind == "adaptive_policy":
        return ("CONTINUE", ("CONTINUE",)) if prog.get("difficulty") == "high" else ("STOP", ("STOP",))
    if kind == "a13_price_identifiability":
        return "ABSTAIN", ("ABSTAIN",)
    raise ValueError(f"Unsupported semantic_program kind {kind!r}")
