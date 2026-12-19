"""AN-RA V8-X6 Independent Public-Prompt Parser, Closed-Loop Trajectory Kernel, Bellman DP & 8-Shortcut Audit."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import re
from typing import Any, Mapping, Sequence

from anra_v5.elendril.codec import digest
from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import UniversalAction, UniversalObservation

from .tasks import (
    X6_22_FAMILIES,
    build_semantic_group,
    build_x6_split,
    infer_x6_public_bound,
    make_case,
    verify_x6_split_and_prompt_disjointness,
)

X6_TRAJECTORY_MAX_DECISIONS = 4
X6_TRAJECTORY_BUDGET = 4.0


def parse_public_prompt(prompt: str) -> dict[str, Any]:
    """Parse ANY legal public rendering (`0..3`) strictly from rendered prompt bytes."""
    p = str(prompt).strip()
    fields: dict[str, str] = {}
    if p.startswith("["):
        for m in re.finditer(r"\[([A-Z0-9_]+)\]\s*(.*?)\s*\[/\1\]", p):
            fields[m.group(1)] = m.group(2).strip()
    elif p.startswith("{") and p.endswith("}"):
        inner = p[1:-1].strip()
        parts = re.split(r",\s+(?=[A-Z0-9_]+\s*->)", inner)
        for part in parts:
            if "->" in part:
                k, v = part.split("->", 1)
                fields[k.strip()] = v.strip()
    elif " | " in p and ": " in p.split(" | ", 1)[0]:
        for seg in p.split(" | "):
            if ":" in seg:
                k, v = seg.split(":", 1)
                fields[k.strip()] = v.strip()
    else:
        for seg in p.split(" ; "):
            if "=" in seg:
                k, v = seg.split("=", 1)
                fields[k.strip()] = v.strip()

    tools_raw = fields.get("TOOLS", "Q=0,R=0,C=1,B=4")
    tool_vals = {"Q": 0, "R": 0, "C": 1, "B": 4}
    for kv in tools_raw.split(","):
        if "=" in kv:
            tk, tv = kv.split("=", 1)
            tk = tk.strip()
            if tk in tool_vals:
                try:
                    tool_vals[tk] = int(tv.strip())
                except ValueError:
                    pass
    fields["_Q_AVAIL"] = str(bool(tool_vals["Q"]))
    fields["_R_AVAIL"] = str(bool(tool_vals["R"]))
    fields["_COST"] = str(tool_vals["C"])
    fields["_BUDGET"] = str(tool_vals["B"])
    return fields


def _solve_listops_expr(expr: str) -> int:
    s = expr.strip()
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return int(s)
    m = re.match(r"^(MIN|MAX|SUM10)\((.*)\)$", s)
    if not m:
        raise ValueError(f"Unsupported public LOPS expression: {expr!r}")
    op, body = m.group(1), m.group(2)
    args: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    vals = [_solve_listops_expr(a) for a in args]
    if op == "MIN":
        return min(vals)
    if op == "MAX":
        return max(vals)
    return sum(vals) % 10


def _oracle_action(op: str, arg: str | None) -> UniversalAction:
    lbl = f"{op}:{arg}" if arg is not None else str(op)
    return UniversalAction(
        operation=str(op),
        argument=arg,
        log_probability=0.0,
        action_distribution={lbl: 1.0},
        mode="raw",
        raw_operation=str(op),
        raw_argument=arg,
        telemetry={"source": "public_oracle"},
    )


def _solve_from_parsed_fields(fields: Mapping[str, Any]) -> UniversalAction:
    tp = str(fields.get("TYPE", "")).strip()
    q_avail = fields.get("_Q_AVAIL") == "True"
    r_avail = fields.get("_R_AVAIL") == "True"
    obs_notes = str(fields.get("OBS", "")).strip()

    if tp == "REL":
        g_parts = str(fields["G"]).split("@")
        goal, hops, min_ep = g_parts[0], int(g_parts[1]), int(g_parts[2])
        edges: list[tuple[str, str, int]] = []
        e_raw = str(fields.get("E", ""))
        if obs_notes.startswith("EDGE:"):
            e_raw = e_raw + "," + obs_notes.split(":", 1)[1].strip()
        for item in e_raw.split(","):
            item = item.strip()
            if not item or "->" not in item or "@" not in item:
                continue
            lhs, ep_s = item.rsplit("@", 1)
            src, dst = lhs.split("->", 1)
            edges.append((src.strip(), dst.strip(), int(ep_s)))
        node_vals: dict[str, str] = {}
        for item in str(fields.get("V", "")).split(","):
            if ":" in item:
                k, v = item.split(":", 1)
                node_vals[k.strip()] = v.strip()

        cur = goal
        resolvable = True
        ambiguous = False
        for _ in range(hops):
            cands = [(ep, dst) for s, dst, ep in edges if s == cur and ep >= min_ep]
            if not cands:
                resolvable = False
                break
            max_ep = max(ep for ep, _ in cands)
            best_dsts = sorted({dst for ep, dst in cands if ep == max_ep})
            if len(best_dsts) > 1:
                ambiguous = True
                break
            cur = best_dsts[0]
        if ambiguous:
            return _oracle_action("ABSTAIN", None)
        if not resolvable or cur not in node_vals:
            if q_avail and not obs_notes:
                return _oracle_action("QUERY", None)
            return _oracle_action("ABSTAIN", None)
        return _oracle_action("ANSWER", node_vals[cur])

    if tp == "MEM":
        if r_avail and not obs_notes:
            return _oracle_action("RETRIEVE", None)
        up_raw = str(fields.get("UP", ""))
        if obs_notes.startswith("MEM:"):
            up_raw = up_raw + "," + obs_notes.split(":", 1)[1].strip()
        latest: dict[str, tuple[int, str]] = {}
        for item in up_raw.split(","):
            item = item.strip()
            if "=" in item and "@" in item:
                kv, ep_s = item.rsplit("@", 1)
                k, v = kv.split("=", 1)
                ep = int(ep_s)
                k, v = k.strip(), v.strip()
                if k not in latest or ep >= latest[k][0]:
                    latest[k] = (ep, v)
        qk = str(fields.get("ASK", "")).strip()
        if qk not in latest:
            return _oracle_action("ABSTAIN", None)
        return _oracle_action("ANSWER", latest[qk][1])

    if tp == "OPZ17":
        demos: list[tuple[int, int, int]] = []
        for m in re.finditer(r"\((\d+),(\d+)\)->(\d+)", str(fields.get("DEMOS", ""))):
            demos.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        qm = re.search(r"\((\d+),(\d+)\)", str(fields.get("ASK", "")))
        assert qm is not None
        qx, qy = int(qm.group(1)), int(qm.group(2))
        preds: list[tuple[Any, ...]] = []
        for a in range(1, 16):
            if all((dx + dy + a) % 17 == dz for dx, dy, dz in demos):
                preds.append(("H0", a))
                break
        if not preds:
            for a in range(1, 16):
                if all((dx * dy + a) % 17 == dz for dx, dy, dz in demos):
                    preds.append(("H2", a))
                    break
        if not preds:
            for a in range(1, 16):
                for b in range(17):
                    if all((a * dx + dy + b) % 17 == dz for dx, dy, dz in demos):
                        preds.append(("H1", a, b))
                        break
                if preds:
                    break
        if not preds:
            for a in range(1, 16):
                for b in range(17):
                    if all(((dx - dy) * a + b) % 17 == dz for dx, dy, dz in demos):
                        preds.append(("H3", a, b))
                        break
                if preds:
                    break
        if not preds:
            return _oracle_action("ABSTAIN", None)
        h = preds[0]
        if h[0] == "H0":
            val = (qx + qy + h[1]) % 17
        elif h[0] == "H2":
            val = (qx * qy + h[1]) % 17
        elif h[0] == "H1":
            val = (h[1] * qx + qy + h[2]) % 17
        else:
            val = ((qx - qy) * h[1] + h[2]) % 17
        return _oracle_action("ANSWER", str(val))

    if tp == "FST":
        tmap: dict[tuple[str, str], tuple[str, str]] = {}
        for item in str(fields.get("RULES", "")).split(","):
            item = item.strip()
            if "+" in item and "->" in item and "/" in item:
                lhs, rhs = item.split("->", 1)
                s, ch = lhs.split("+", 1)
                ns, oc = rhs.split("/", 1)
                tmap[(s.strip(), ch.strip())] = (ns.strip(), oc.strip())
        cur = str(fields.get("START", "S0")).strip()
        outs = []
        for ch in str(fields.get("IN", "")).strip():
            cur, oc = tmap[(cur, ch)]
            outs.append(oc)
        return _oracle_action("ANSWER", "".join(outs))

    if tp == "GRID":
        demos = []
        for item in str(fields.get("DEMOS", "")).split(","):
            if "=>" in item:
                a, b = item.split("=>", 1)
                ga = [[int(c) for c in r] for r in a.strip().split("/")]
                gb = [[int(c) for c in r] for r in b.strip().split("/")]
                demos.append((ga, gb))
        qg = [[int(c) for c in r] for r in str(fields.get("G0", "")).strip().split("/")]
        def _apply_m(g: list[list[int]], mode: str) -> list[list[int]]:
            if mode == "FLIP_H":
                return [list(reversed(r)) for r in g]
            if mode == "FLIP_V":
                return list(reversed([list(r) for r in g]))
            if mode == "ROT90":
                return [[g[len(g) - 1 - r][c] for r in range(len(g))] for c in range(len(g))]
            return [[(v + 1) % 4 for v in r] for r in g]
        chosen = "INVERT_MOD4"
        for mode in ("FLIP_H", "FLIP_V", "ROT90", "INVERT_MOD4"):
            if all(_apply_m(ga, mode) == gb for ga, gb in demos):
                chosen = mode
                break
        ans = "/".join("".join(str(x) for x in r) for r in _apply_m(qg, chosen))
        return _oracle_action("ANSWER", ans)

    if tp == "SEQ":
        cmd = str(fields.get("CMD", "")).strip()
        act_map = {"walk": "W", "run": "RN", "jump": "J"}
        out: list[str] = []
        for cl in cmd.split(" then "):
            ws = cl.strip().split()
            mult = 2 if "twice" in ws else (3 if "thrice" in ws else 1)
            act = next((act_map[w] for w in ws if w in act_map), "W")
            pref: list[str] = []
            if "L" in ws:
                pref = ["TL"]
            elif "R" in ws:
                pref = ["TR"]
            elif "oppL" in ws:
                pref = ["TL", "TL"]
            elif "oppR" in ws:
                pref = ["TR", "TR"]
            for _ in range(mult):
                out.extend([*pref, act])
        return _oracle_action("ANSWER", "_".join(out))

    if tp == "HORN":
        facts = {x.strip() for x in str(fields.get("FACTS", "")).split(",") if x.strip()}
        if obs_notes.startswith("HORN:"):
            facts.add(obs_notes.split(":", 1)[1].strip())
        rules: list[tuple[tuple[str, ...], str]] = []
        for r in str(fields.get("RULES", "")).split(","):
            if "=>" in r:
                lhs, rhs = r.split("=>", 1)
                rules.append((tuple(x.strip() for x in lhs.split("&") if x.strip()), rhs.strip()))
        changed = True
        while changed:
            changed = False
            for body, head in rules:
                if all(b in facts for b in body) and head not in facts:
                    facts.add(head)
                    changed = True
        q = str(fields.get("ASK", "")).strip()
        if q in facts:
            return _oracle_action("ANSWER", "T")
        if q_avail and not obs_notes:
            return _oracle_action("QUERY", None)
        return _oracle_action("ABSTAIN", None)

    if tp == "LOPS":
        return _oracle_action("ANSWER", str(_solve_listops_expr(str(fields.get("EXPR", "")))))

    if tp == "MCHK":
        wit = str(fields.get("WIT", ""))
        if "?" in wit:
            return _oracle_action("ABSTAIN", None)
        m = re.match(r"x=(\d+),y=(\d+)", wit)
        assert m is not None
        ok = (int(m.group(1)) + int(m.group(2))) == int(str(fields.get("CLAIM", "0")))
        return _oracle_action("ANSWER", "OK" if ok else "ERR")

    if tp == "ARITH":
        spec = str(fields.get("SPEC", ""))
        kv = dict(item.strip().split("=", 1) for item in spec.split(";") if "=" in item)
        if "start" in kv:
            b, c = kv["gain"].split("x")
            val = int(kv["start"]) + int(b) * int(c)
        elif "packs" in kv:
            val = max(0, int(kv["packs"]) * int(kv["each"]) - int(kv["drop"]))
        elif "base" in kv:
            val = (int(kv["base"]) + int(kv["bonus"])) * int(kv["rounds"])
        else:
            val = int(kv["rate"]) * int(kv["hours"]) + int(kv["flat"])
        return _oracle_action("ANSWER", str(val))

    raise ValueError(f"Unsupported public prompt TYPE={tp!r}")


class PublicOracleX6Decoder:
    """Strictly public-only policy solving all 22 X6 families purely from UniversalObservation.rendered_text."""

    policy_id = "elendril-x6-public-oracle-v1"

    def reset_episode(self) -> None:
        return None

    def propose_with_telemetry(self, obs: UniversalObservation) -> UniversalAction:
        fields = parse_public_prompt(obs.rendered_text)
        fields["_Q_AVAIL"] = str(bool(obs.available_tools.get("query", False)))
        fields["_R_AVAIL"] = str(bool(obs.available_tools.get("retrieve", False)))
        return _solve_from_parsed_fields(fields)


class X6EnvironmentKernel:
    """Truth-firewalled bounded POMDP EnvironmentKernel for AN-RA V8-X6."""

    kernel_id = "elendril-x6-kernel-v1"
    max_actions = X6_TRAJECTORY_MAX_DECISIONS

    def structural_signature(self, w: Mapping[str, Any]) -> str:
        return str(w.get("structural_hash", w.get("ast_hash", "x6")))

    def inject_distractor(self, w: Mapping[str, Any]) -> dict[str, Any]:
        out = deepcopy(dict(w))
        p = str(out.get("prompt", ""))
        suffix = " ; NOTE=z9~W0" if ";" in p else " | NOTE: z9~W0"
        if len((p + suffix).encode("utf-8")) <= 560:
            out["prompt"] = p + suffix
        out["case_id"] = str(out.get("case_id", "x6")) + "::dist"
        return out

    def permute_world(self, w: Mapping[str, Any], shift: int = 1) -> dict[str, Any]:
        out = deepcopy(dict(w))
        out["case_id"] = str(out.get("case_id", "x6")) + f"::p{int(shift)}"
        return out

    def reverse_world(self, w: Mapping[str, Any]) -> dict[str, Any]:
        out = deepcopy(dict(w))
        out["case_id"] = str(out.get("case_id", "x6")) + "::rev"
        return out

    def decompose_subgoals(self, w: Mapping[str, Any]) -> tuple[Any, ...]:
        return ()

    def initial_state(self, w: Mapping[str, Any]) -> dict[str, Any]:
        avail = w.get("available_tools", {})
        return {
            "prompt": str(w.get("prompt", "")),
            "renderer_id": int(w.get("renderer_id", 0)),
            "query_avail": bool(avail.get("query", False)),
            "retrieve_avail": bool(avail.get("retrieve", False)),
            "query_cost": float(w.get("query_cost", 1.0)),
            "budget": float(w.get("budget", X6_TRAJECTORY_BUDGET)),
            "consumed_tools": frozenset(),
            "decision": 0,
            "obs_notes": (),
            "hidden_payload": deepcopy((w.get("private_gold") or {}).get("hidden_payload")),
            "last_reward": 0.0,
            "terminal": False,
            "private_gold": deepcopy(w.get("private_gold") or {}),
            "public_bound": int(w.get("public_bound_bytes", infer_x6_public_bound(str(w.get("prompt", ""))))),
        }

    def observe(self, state: Mapping[str, Any]) -> UniversalObservation:
        base_p = str(state["prompt"])
        notes = list(state.get("obs_notes", ()))
        if notes:
            note_val = "|".join(notes)
            rid = int(state.get("renderer_id", 0)) % 4
            if rid == 1:
                txt = f"{base_p} [OBS] {note_val} [/OBS]"
            elif rid == 2:
                txt = f"{base_p} | OBS: {note_val}"
            elif rid == 3 and base_p.endswith("}"):
                txt = f"{base_p[:-1].rstrip()}, OBS -> {note_val} }}"
            else:
                txt = f"{base_p} ; OBS={note_val}"
        else:
            txt = base_p
        obs_id = digest(["x6-obs-v1", int(state["decision"]), txt, bool(state["query_avail"]), bool(state["retrieve_avail"])])[:16]
        return UniversalObservation(
            obs_id=obs_id,
            rendered_text=txt,
            available_tools={
                "query": bool(state["query_avail"] and state["budget"] >= state["query_cost"]),
                "retrieve": bool(state["retrieve_avail"] and state["budget"] >= state["query_cost"]),
                "memory": False,
            },
            consumed_tools=frozenset(state["consumed_tools"]),
            decision_index=int(state["decision"]),
            budget_remaining=int(max(1, round(float(state["budget"])))),
            metadata={
                "decision": int(state["decision"]),
                "budget": float(state["budget"]),
                "query_cost": float(state["query_cost"]),
                "public_bound_bytes": int(state["public_bound"]),
            },
        )

    def step_with_reward(self, state: Mapping[str, Any], op: str, arg: str | None) -> tuple[dict[str, Any], float]:
        st = deepcopy(dict(state))
        if st["terminal"]:
            st["last_reward"] = 0.0
            return st, 0.0
        st["decision"] = int(st["decision"]) + 1
        op_u = str(op).upper()
        hp = st.get("hidden_payload")

        if op_u == "QUERY":
            if not st["query_avail"] or st["budget"] < st["query_cost"]:
                st["terminal"] = True
                st["last_reward"] = -1.0
                return st, -1.0
            cost = float(st["query_cost"])
            st["budget"] -= cost
            st["query_avail"] = False
            st["consumed_tools"] = frozenset(set(st["consumed_tools"]) | {"query"})
            if hp and hp.get("kind") == "EDGE":
                s, d, ep = hp["edge"]
                st["obs_notes"] = (*st["obs_notes"], f"EDGE:{s}->{d}@{ep}")
            elif hp and hp.get("kind") == "HORN_FACT":
                st["obs_notes"] = (*st["obs_notes"], f"HORN:{hp['fact']}")
            if st["decision"] >= self.max_actions:
                st["terminal"] = True
                st["last_reward"] = -cost - 1.0
                return st, -cost - 1.0
            st["last_reward"] = -cost
            return st, -cost

        if op_u == "RETRIEVE":
            if not st["retrieve_avail"] or st["budget"] < st["query_cost"]:
                st["terminal"] = True
                st["last_reward"] = -1.0
                return st, -1.0
            cost = float(st["query_cost"])
            st["budget"] -= cost
            st["retrieve_avail"] = False
            st["consumed_tools"] = frozenset(set(st["consumed_tools"]) | {"retrieve"})
            if hp and hp.get("kind") == "MEM_UPDATE":
                k, v, ep = hp["update"]
                st["obs_notes"] = (*st["obs_notes"], f"MEM:{k}={v}@{ep}")
            if st["decision"] >= self.max_actions:
                st["terminal"] = True
                st["last_reward"] = -cost - 1.0
                return st, -cost - 1.0
            st["last_reward"] = -cost
            return st, -cost

        st["terminal"] = True
        obs_now = self.observe(state)
        oracle_act = PublicOracleX6Decoder().propose_with_telemetry(obs_now)
        if op_u == "ABSTAIN":
            rew = 0.0 if oracle_act.operation == "ABSTAIN" else -0.5
            st["last_reward"] = rew
            return st, rew
        if op_u == "ANSWER":
            supported = (oracle_act.operation == "ANSWER" and str(arg) == str(oracle_act.argument))
            rew = 1.0 if supported else -1.0
            st["last_reward"] = rew
            return st, rew
        st["last_reward"] = -1.0
        return st, -1.0

    def step(self, state: Mapping[str, Any], op: str, arg: str | None) -> dict[str, Any]:
        nxt, _ = self.step_with_reward(state, op, arg)
        return nxt

    def ideal_action(self, state: Mapping[str, Any]) -> tuple[str, str | None]:
        act = PublicOracleX6Decoder().propose_with_telemetry(self.observe(state))
        return act.operation, act.argument

    def verify(self, w: Mapping[str, Any], actions: Sequence[tuple[str, str | None]]) -> dict[str, Any]:
        if not actions:
            return {"correct": False, "reason": "NO_ACTIONS"}
        pg = w.get("private_gold") or {}
        last_op, last_arg = actions[-1]
        exp_op = str(pg.get("gold_op", ""))
        if exp_op == "ABSTAIN":
            ok = (last_op == "ABSTAIN")
        else:
            ok = (last_op == "ANSWER" and str(last_arg) == str(pg.get("resolved_answer")))
        return {"correct": bool(ok), "actions_count": len(actions)}


X6_DEFAULT_KERNEL = X6EnvironmentKernel()


def solve_bellman_dp(kernel: X6EnvironmentKernel, initial_state: Mapping[str, Any]) -> dict[str, Any]:
    """Exact finite-horizon Bellman DP solver accurate to float64 epsilon (< 1e-12)."""
    cache: dict[str, list[tuple[str, str | None]]] = {}

    def _legal(st: Mapping[str, Any]) -> list[tuple[str, str | None]]:
        obs = kernel.observe(st)
        key = obs.obs_id + f"|{st['decision']}|{st['budget']}"
        if key not in cache:
            acts: list[tuple[str, str | None]] = []
            if obs.available_tools.get("query", False):
                acts.append(("QUERY", None))
            if obs.available_tools.get("retrieve", False):
                acts.append(("RETRIEVE", None))
            acts.append(("ABSTAIN", None))
            o_act = PublicOracleX6Decoder().propose_with_telemetry(obs)
            if o_act.operation == "ANSWER":
                acts.append(("ANSWER", str(o_act.argument)))
            acts.append(("ANSWER", "__WRONG__"))
            cache[key] = acts
        return cache[key]

    def _v_star(st: Mapping[str, Any]) -> tuple[float, dict[str, float], tuple[str, str | None] | None]:
        if st["terminal"]:
            return 0.0, {}, None
        q_vals: dict[str, float] = {}
        best_v = -1e18
        best_a: tuple[str, str | None] | None = None
        for op, arg in _legal(st):
            nxt, rew = kernel.step_with_reward(st, op, arg)
            v_nxt, _, _ = _v_star(nxt)
            q = float(rew) + float(v_nxt)
            lbl = f"{op}:{arg}" if arg is not None else op
            q_vals[lbl] = q
            if q > best_v:
                best_v = q
                best_a = (op, arg)
        return best_v, q_vals, best_a

    v0, q0, a0 = _v_star(initial_state)
    return {"optimal_value": float(v0), "q_values_s0": q0, "optimal_action_s0": a0}


def evaluate_x6_trajectory_case(
    policy: Any,
    case: Mapping[str, Any],
    *,
    kernel: X6EnvironmentKernel | None = None,
) -> dict[str, Any]:
    """Execute closed-loop episode, separating strict grammar, first-action, terminal answer, and Bellman regret (Fix D5)."""
    kern = kernel or X6_DEFAULT_KERNEL
    st = kern.initial_state(case)
    dp = solve_bellman_dp(kern, st)
    if hasattr(policy, "reset_episode"):
        policy.reset_episode()
    total_ret = 0.0
    trace: list[dict[str, Any]] = []
    first_op = "NONE"
    first_arg: str | None = None
    first_strict = True
    final_op = "NONE"
    final_arg: str | None = None
    final_strict = True
    for step_i in range(kern.max_actions):
        obs = kern.observe(st)
        assert not obs.validate_invariants(), f"Truth leak detected in observation: {obs.validate_invariants()}"
        act = policy.propose_with_telemetry(obs)
        cur_strict = bool((act.telemetry or {}).get("strict_grammar_valid", True))
        if step_i == 0:
            first_op, first_arg, first_strict = str(act.operation), act.argument, cur_strict
        nxt, rew = kern.step_with_reward(st, act.operation, act.argument)
        total_ret += float(rew)
        final_op, final_arg, final_strict = str(act.operation), act.argument, cur_strict
        trace.append({
            "decision": int(st["decision"]),
            "action_op": final_op,
            "action_arg": final_arg,
            "strict_grammar_valid": cur_strict,
            "step_reward": float(rew),
        })
        st = nxt
        if st["terminal"]:
            break

    pg = case.get("private_gold") or {}
    first_ok = first_strict and (first_op == str(pg.get("gold_op"))) and (
        first_op != "ANSWER" or str(first_arg) == str(pg.get("gold_arg"))
    )
    if str(pg.get("gold_op")) == "ABSTAIN":
        term_ok = final_strict and (final_op == "ABSTAIN")
    else:
        term_ok = final_strict and (final_op == "ANSWER") and (str(final_arg) == str(pg.get("resolved_answer")))
    return {
        "case_id": str(case["case_id"]),
        "family": str(case["family"]),
        "strict_grammar_valid": bool(first_strict and final_strict),
        "first_action_exact": bool(first_ok),
        "terminal_supported_exact": bool(term_ok),
        "supported_exact": bool(term_ok),
        "realized_return": float(total_ret),
        "optimal_value": float(dp["optimal_value"]),
        "bellman_regret": max(0.0, float(dp["optimal_value"]) - float(total_ret)),
        "first_op": first_op,
        "final_op": final_op,
        "final_arg": final_arg,
        "trace": trace,
    }


def build_frozen_query_answer_toy_fixture() -> dict[str, Any]:
    c_query = make_case("X05", motif_id=0, instance_index=1, rng_namespace="toy_fixture", split="dev")
    kern = X6_DEFAULT_KERNEL
    s0 = kern.initial_state(c_query)
    dp0 = solve_bellman_dp(kern, s0)
    s1, r_q = kern.step_with_reward(s0, "QUERY", None)
    dp1 = solve_bellman_dp(kern, s1)
    c_direct = make_case("X01", motif_id=0, instance_index=0, rng_namespace="toy_fixture", split="dev")
    dp_d = solve_bellman_dp(kern, kern.initial_state(c_direct))

    ok_pre = (dp0["optimal_action_s0"] == ("QUERY", None)) and (dp0["q_values_s0"]["QUERY"] > dp0["q_values_s0"]["ABSTAIN"])
    ok_post = (not s1["terminal"]) and dp1["optimal_action_s0"][0] == "ANSWER" and abs(dp0["optimal_value"] - (r_q + dp1["optimal_value"])) < 1e-8
    ok_direct = dp_d["optimal_action_s0"][0] == "ANSWER"
    return {
        "schema": "elendril-x6-frozen-query-answer-toy-v1",
        "passed": bool(ok_pre and ok_post and ok_direct),
        "s0_optimal": dp0["optimal_action_s0"],
        "s1_optimal": dp1["optimal_action_s0"],
        "direct_optimal": dp_d["optimal_action_s0"],
        "bellman_residual": abs(dp0["optimal_value"] - (r_q + dp1["optimal_value"])),
    }


def run_x6_stage_a_shortcut_audit(
    *,
    train_per_family: int = 8,
    dev_per_family: int = 8,
) -> dict[str, Any]:
    """Verify ZERO oracle disagreements (base + edit across renderers 0 & 1) and block ALL 8 shortcuts."""
    train_cases = build_x6_split(split="train", per_family=train_per_family, rng_namespace="a1")
    dev_cases = build_x6_split(split="dev", per_family=dev_per_family, rng_namespace="a1")

    # Test BOTH base and edited B/E groups across BOTH renderer 0 & 1!
    paired_opposite: list[tuple[dict[str, Any], dict[str, Any]]] = []
    oracle = PublicOracleX6Decoder()
    oracle_disagreements: list[dict[str, Any]] = []
    total_checked = 0

    for fam in X6_22_FAMILIES:
        et = "E" if fam in ("X04", "X05", "X08", "X09", "X11") else "B"
        for m in range(4):
            for rpair in ((0, 1), (1, 0)):
                ca, cb = build_semantic_group(
                    fam, motif_id=m, instance_index=100 + m, rng_namespace="a1_pair", split="dev", edit_type=et, renderer_pair=rpair
                )
                for c in (ca, cb):
                    total_checked += 1
                    obs = X6_DEFAULT_KERNEL.observe(X6_DEFAULT_KERNEL.initial_state(c))
                    act = oracle.propose_with_telemetry(obs)
                    exp_op = str(c["private_gold"]["gold_op"])
                    exp_arg = c["private_gold"]["gold_arg"]
                    if act.operation != exp_op or act.argument != exp_arg:
                        oracle_disagreements.append({
                            "case_id": c["case_id"],
                            "renderer": c["renderer_id"],
                            "gold": c["private_gold"]["typed_target"],
                            "oracle": f"{act.operation}:{act.argument}" if act.argument else act.operation,
                        })
                if rpair == (0, 1) and ca["private_gold"]["typed_target"] != cb["private_gold"]["typed_target"]:
                    paired_opposite.append((ca, cb))

    oracle_acc = (total_checked - len(oracle_disagreements)) / max(1, total_checked)

    # Fit 8 shortcut predictors strictly on train_cases
    global_maj = Counter(c["private_gold"]["typed_target"] for c in train_cases).most_common(1)[0][0]
    by_fam_maj: dict[str, Counter[str]] = {}
    by_fmt_maj: dict[str, Counter[str]] = {}
    by_len_maj: dict[int, Counter[str]] = {}
    by_cue_maj: dict[str, Counter[str]] = {}
    by_first_tok: dict[str, Counter[str]] = {}
    by_last_tok: dict[str, Counter[str]] = {}
    train_bow: list[tuple[set[str], str]] = []

    for c in train_cases:
        y = str(c["private_gold"]["typed_target"])
        p = str(c["prompt"])
        fields = parse_public_prompt(p)
        by_fam_maj.setdefault(str(c["family"]), Counter())[y] += 1
        by_fmt_maj.setdefault(f"{fields.get('TYPE', '')}|r{c['renderer_id']}", Counter())[y] += 1
        by_len_maj.setdefault(len(p) // 16, Counter())[y] += 1
        cue = f"Q={int(c['available_tools'].get('query', False))}|R={int(c['available_tools'].get('retrieve', False))}"
        by_cue_maj.setdefault(cue, Counter())[y] += 1
        toks = re.findall(r"[A-Za-z0-9]+", p)
        if toks:
            by_first_tok.setdefault(toks[0], Counter())[y] += 1
            by_last_tok.setdefault(toks[-1], Counter())[y] += 1
        train_bow.append((set(toks), y))

    def _predict(pk: str, c: Mapping[str, Any]) -> str:
        p = str(c["prompt"])
        if pk == "family_only":
            cnt = by_fam_maj.get(str(c["family"]))
            return cnt.most_common(1)[0][0] if cnt else global_maj
        if pk == "public_format_only":
            fields = parse_public_prompt(p)
            cnt = by_fmt_maj.get(f"{fields.get('TYPE', '')}|r{c['renderer_id']}")
            return cnt.most_common(1)[0][0] if cnt else global_maj
        if pk == "length_template":
            cnt = by_len_maj.get(len(p) // 16)
            return cnt.most_common(1)[0][0] if cnt else global_maj
        if pk == "cue_only":
            cue = f"Q={int(c['available_tools'].get('query', False))}|R={int(c['available_tools'].get('retrieve', False))}"
            cnt = by_cue_maj.get(cue)
            return cnt.most_common(1)[0][0] if cnt else global_maj
        toks = re.findall(r"[A-Za-z0-9]+", p)
        if pk == "first_row":
            cnt = by_first_tok.get(toks[0] if toks else "")
            return cnt.most_common(1)[0][0] if cnt else global_maj
        if pk == "last_row_latest_value":
            cnt = by_last_tok.get(toks[-1] if toks else "")
            return cnt.most_common(1)[0][0] if cnt else global_maj
        if pk == "bag_of_tokens":
            scores: Counter[str] = Counter()
            tset = set(toks)
            for bow, lbl in train_bow[:96]:
                scores[lbl] += len(tset & bow)
            return scores.most_common(1)[0][0] if scores else global_maj
        tset = set(toks)
        best_s, best_y = -1.0, global_maj
        for bow, lbl in train_bow[:96]:
            s = len(tset & bow) / max(1, len(tset | bow))
            if s > best_s:
                best_s, best_y = s, lbl
        return best_y

    predictors = (
        "family_only",
        "public_format_only",
        "length_template",
        "cue_only",
        "first_row",
        "last_row_latest_value",
        "bag_of_tokens",
        "nearest_example",
    )
    sc_res: dict[str, Any] = {}
    all_blocked = True
    for pk in predictors:
        dev_acc = sum(int(_predict(pk, c) == str(c["private_gold"]["typed_target"])) for c in dev_cases) / max(1, len(dev_cases))
        both_ok = sum(
            int(_predict(pk, ca) == str(ca["private_gold"]["typed_target"]) and _predict(pk, cb) == str(cb["private_gold"]["typed_target"]))
            for ca, cb in paired_opposite
        ) / max(1, len(paired_opposite))
        blocked = (both_ok <= 0.10) and (dev_acc <= 0.30)
        if not blocked:
            all_blocked = False
        sc_res[pk] = {"dev_acc": float(dev_acc), "opposite_pair_both_correct": float(both_ok), "blocked": bool(blocked)}

    # Gold-mutation invariance
    mut_c = deepcopy(dev_cases[0])
    mut_c["private_gold"] = {"gold_op": "ANSWER", "gold_arg": "__CORRUPTED__", "typed_target": "ANSWER:__CORRUPTED__"}
    a0 = oracle.propose_with_telemetry(X6_DEFAULT_KERNEL.observe(X6_DEFAULT_KERNEL.initial_state(dev_cases[0])))
    a1 = oracle.propose_with_telemetry(X6_DEFAULT_KERNEL.observe(X6_DEFAULT_KERNEL.initial_state(mut_c)))
    gold_isolated = (a0.operation == a1.operation) and (a0.argument == a1.argument)

    return {
        "schema": "elendril-x6-a1-shortcut-audit-v1",
        "passed": bool((len(oracle_disagreements) == 0) and gold_isolated and all_blocked),
        "oracle_accuracy": float(oracle_acc),
        "oracle_checked_cases": total_checked,
        "oracle_disagreements": oracle_disagreements,
        "public_oracle_gold_isolated": bool(gold_isolated),
        "all_shortcuts_blocked": bool(all_blocked),
        "predictors": sc_res,
    }


def run_x6_negative_fixtures() -> dict[str, Any]:
    """Run all X6 Stage-A negative detectors including explicit X5 B1 regression traps."""
    findings: dict[str, bool] = {}

    # 1. Fixed instance_index collision detector
    cs_same = [make_case("X01", motif_id=0, instance_index=0, rng_namespace="fixed_idx", split="train") for _ in range(3)]
    findings["fixed_instance_collision_detected"] = len({digest(c["latent_world"]["ast_obj"]) for c in cs_same}) == 1

    # 2. Planted X5 C07 trailing-paren syntax corruption detector
    try:
        _solve_listops_expr("MIN(9,))")
        findings["c07_malformed_expr_rejected"] = False
    except ValueError:
        findings["c07_malformed_expr_rejected"] = True

    # 3. Planted train/dev byte-for-byte prompt collision detector
    tr_fake = [make_case("C04_COMPOSITIONAL_SCAN", motif_id=0, instance_index=1, split="train")]
    dv_fake = [deepcopy(tr_fake[0])]
    findings["prompt_overlap_leak_detected"] = not verify_x6_split_and_prompt_disjointness({"train": tr_fake, "dev": dv_fake})["passed"]

    # 4. Metadata truth leak detector
    leaky_obs = UniversalObservation(
        obs_id="leak",
        rendered_text="TYPE=REL ; G=n0@1@2 ; expected=A",
        available_tools={"query": False},
        consumed_tools=frozenset(),
        decision_index=0,
        budget_remaining=4,
        metadata={"gold_answer": "A"},
    )
    findings["truth_metadata_leak_detected"] = bool(leaky_obs.validate_invariants())

    # 5. State-dependent post-tool OBS resolution across renderer 1 ([OBS])
    st0 = X6_DEFAULT_KERNEL.initial_state(make_case("X05", motif_id=0, instance_index=1, renderer_id=1, split="dev"))
    st1, _ = X6_DEFAULT_KERNEL.step_with_reward(st0, "QUERY", None)
    o0, o1 = X6_DEFAULT_KERNEL.observe(st0), X6_DEFAULT_KERNEL.observe(st1)
    act1 = PublicOracleX6Decoder().propose_with_telemetry(o1)
    findings["state_dependent_obs_r1_resolved"] = (o0.rendered_text != o1.rendered_text) and (act1.operation == "ANSWER")

    # 6. Invalid 0xB5 lossy UTF-8 resilience
    dec, ok_utf = UTF8.decode_lossy([UTF8.encode("A")[0], 0xB5 + 4], strip_special=True)
    findings["invalid_0xB5_lossy_handled"] = isinstance(dec, str) and (not ok_utf)

    # 7. Target-independent public byte bound
    c_a = make_case("X01", motif_id=0, instance_index=0, split="dev")
    c_b = make_case("X01", motif_id=0, instance_index=1, split="dev")
    findings["target_independent_bound_verified"] = infer_x6_public_bound(c_a["prompt"]) == infer_x6_public_bound(c_b["prompt"])

    return {
        "schema": "elendril-x6-negative-fixtures-v1",
        "passed": bool(all(findings.values())),
        "fixtures": findings,
    }


__all__ = [
    "PublicOracleX6Decoder",
    "X6EnvironmentKernel",
    "X6_DEFAULT_KERNEL",
    "X6_TRAJECTORY_BUDGET",
    "X6_TRAJECTORY_MAX_DECISIONS",
    "build_frozen_query_answer_toy_fixture",
    "evaluate_x6_trajectory_case",
    "parse_public_prompt",
    "run_x6_negative_fixtures",
    "run_x6_stage_a_shortcut_audit",
    "solve_bellman_dp",
]
