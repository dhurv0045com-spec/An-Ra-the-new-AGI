"""Xavier 6 complete 4-suite GPU evaluation:
Suite A: Xavier 5 apples-to-apples parity (seeds 7201-7208).
Suite B: Continuous online neural adaptation under unseen sensor drift (frozen/naive/replay/xavier6).
Suite C: Long-horizon memory consolidation beyond 16 worlds (24 phases, 20 distinct worlds).
Suite D: Recovery from genuinely unfamiliar world rules (xor_parity, coupled_swap_copy, majority_3bit, held-out nibble_rotate_add).
"""

import copy
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
import torch

from .xavier5 import Tracker as Tracker5
from .xavier5_trial import make as make_x5
from .xavier6 import Tracker6, Xavier6
from .xavier6_neural import GeneralNeuralDynamics, sensor_drifted


# ---- Unfamiliar World Rule Generators (strictly OUTSIDE Xavier 5's degree-2 EFFECTS!) ----

def make_unfamiliar_law(family, seed):
    rng = Random(seed)
    table = np.zeros((256, 8), dtype=np.uint8)
    if family == "xor_parity":
        # Degree-3 Boolean parity precondition: action a>=4 flips bit a iff parity of 3 other bits matches
        triples = [rng.sample([j for j in range(8) if j != a], 3) for a in range(8)]
        parities = [rng.randrange(2) for _ in range(8)]
        for s in range(256):
            for a in range(8):
                if a < 4:
                    table[s, a] = s ^ (1 << a)
                else:
                    b0, b1, b2 = triples[a]
                    p = ((s >> b0) & 1) ^ ((s >> b1) & 1) ^ ((s >> b2) & 1)
                    table[s, a] = s ^ (1 << a) if p == parities[a] else s
        return table
    if family == "coupled_swap_copy":
        # Multi-bit coupled actions: swaps / conditional copies affecting 2-3 bits together
        pairs = [(a, (a + 3) % 8) for a in range(8)]
        ctrls = [rng.randrange(8) for _ in range(8)]
        for s in range(256):
            for a in range(8):
                if a < 2:
                    # Swap two bits unconditionally
                    i, j = pairs[a]
                    bi, bj = (s >> i) & 1, (s >> j) & 1
                    nxt = s ^ (((bi ^ bj) << i) | ((bi ^ bj) << j))
                    table[s, a] = nxt
                elif a < 5:
                    # Flip a pair of bits if control bit is 1
                    i, j = pairs[a]
                    c = ctrls[a]
                    table[s, a] = s ^ ((1 << i) | (1 << j)) if ((s >> c) & 1) else s
                else:
                    # Copy bit j into bit i
                    i, j = pairs[a]
                    bi, bj = (s >> i) & 1, (s >> j) & 1
                    table[s, a] = s ^ ((bi ^ bj) << i)
        return table
    if family == "majority_3bit":
        # Symmetric 3-literal majority threshold (degree-3 non-sparse Boolean!)
        triples = [rng.sample([j for j in range(8) if j != a], 3) for a in range(8)]
        pols = [rng.randrange(2) for _ in range(8)]
        for s in range(256):
            for a in range(8):
                if a < 4:
                    table[s, a] = s ^ (1 << a)
                else:
                    b0, b1, b2 = triples[a]
                    votes = ((s >> b0) & 1) + ((s >> b1) & 1) + ((s >> b2) & 1)
                    en = (votes >= 2) if pols[a] == 1 else (votes <= 1)
                    table[s, a] = s ^ (1 << a) if en else s
        return table
    if family == "nibble_rotate_add":
        # STRICTLY HELD-OUT (never tuned on!): 4-bit arithmetic add/subtract with carry + nibble swap/rotate
        for s in range(256):
            lo, hi = s & 15, (s >> 4) & 15
            for a in range(8):
                if a == 0:
                    nlo, nhi = (lo + 1) & 15, hi
                elif a == 1:
                    nlo, nhi = (lo - 1) & 15, hi
                elif a == 2:
                    nlo, nhi = lo, (hi + 1) & 15
                elif a == 3:
                    nlo, nhi = lo, (hi - 1) & 15
                elif a == 4:
                    nlo, nhi = hi, lo
                elif a == 5:
                    nlo, nhi = ((lo << 1) | (lo >> 3)) & 15, hi
                elif a == 6:
                    nlo, nhi = lo, ((hi >> 1) | (hi << 3)) & 15
                else:
                    nlo, nhi = (lo ^ hi) & 15, hi
                table[s, a] = (nhi << 4) | nlo
        return table
    raise ValueError(f"unknown unfamiliar rule family: {family}")


def make_familiar_law(seed, phase_idx=0):
    rng = Random(seed * 31 + phase_idx)
    order = rng.sample(range(4), 4)
    table = np.zeros((256, 8), dtype=np.uint8)
    for s in range(256):
        for a in range(8):
            enabled = a < 4 or ((s >> order[a - 4]) & 1) == ((phase_idx + a) % 2)
            table[s, a] = s ^ (1 << a) if enabled else s
    return table


def _roll_phases(law_list, lengths, seed, skip_prob=0.03):
    rng = Random(seed)
    state = rng.randrange(256)
    states = [state]
    actions = []
    phases = []
    for tbl, n in zip(law_list, lengths, strict=True):
        phases.append((len(actions), n, tbl))
        for _ in range(n):
            a = rng.randrange(8)
            actions.append(a)
            if rng.random() >= skip_prob:
                state = int(tbl[state, a])
            states.append(state)
    return states, actions, phases


# ---- Suite A: Xavier 5 Apples-to-Apples Parity ----

@torch.no_grad()
def run_suite_a(agent, out_path):
    rows = []
    for seed in range(7201, 7209):
        for kind in ("change", "stable", "stress"):
            states, actions, phases = make_x5(seed, kind == "stable")
            stress = kind == "stress"
            x = sensor_drifted(
                torch.tensor(states),
                torch.Generator().manual_seed(seed + 800),
                "stress" if stress else "moderate",
            )
            codes = torch.cat(
                [agent.unified.decode(b.cuda())[0].cpu() for b in x.split(256)]
            ).tolist()
            t6 = Tracker6(use_neural_fallback=False, device="cuda")
            t6.previous = codes[0]
            samples = []
            events = []
            for j, a in enumerate(actions):
                pred = None if t6.table is None else int(t6.table[codes[j], a])
                ev = t6.update(a, codes[j + 1])
                if ev in ("acquire", "repair", "recall", "consolidate", "repair_neural", "full"):
                    events.append([j + 1, ev, t6.active])
                samples.append((pred, t6.table))

            pstats = []
            for start, n, truth in phases:
                correct = answered = actual = 0
                end = start + n
                for idx_t in range(start, end):
                    p = samples[idx_t][0]
                    if p is not None:
                        answered += 1
                        actual += int(p == states[idx_t + 1])
                        correct += int(p == int(truth[codes[idx_t], actions[idx_t]]))
                tbl = samples[end - 1][1]
                pstats.append({
                    "start": start,
                    "length": n,
                    "correct": correct,
                    "answered": answered,
                    "actual": actual,
                    "final_edges": 0 if tbl is None else int((tbl == truth).sum()),
                    "recovery": next(
                        (
                            idx_t - start + 1
                            for idx_t in range(start, end)
                            if samples[idx_t][1] is not None
                            and (samples[idx_t][1] == truth).mean() >= 0.98
                        ),
                        None,
                    ),
                    "events": [e for e in events if start < e[0] <= end],
                })
            rows.append({
                "seed": seed,
                "kind": kind,
                "observations": len(states),
                "decoded": sum(a == b for a, b in zip(codes, states, strict=True)),
                "slots_used": len(t6.schemas),
                "consolidations": t6.consolidations,
                "phases": pstats,
            })

    summary = {}
    for kind in ("change", "stable", "stress"):
        sub = [r for r in rows if r["kind"] == kind]
        rec_p = [p["recovery"] for r in sub for p in r["phases"]]
        ret_p = [r["phases"][3]["recovery"] for r in sub if r["phases"][3]["recovery"] is not None]
        summary[kind] = {
            "correct": sum(p["correct"] for r in sub for p in r["phases"]),
            "answered": sum(p["answered"] for r in sub for p in r["phases"]),
            "decoded": sum(r["decoded"] for r in sub),
            "observations": sum(r["observations"] for r in sub),
            "phases_recovered": sum(x is not None for x in rec_p),
            "total_phases": len(rec_p),
            "return_recovered": len(ret_p),
            "return_median_steps": statistics.median(ret_p) if ret_p else None,
            "mean_slots_used": round(statistics.mean(r["slots_used"] for r in sub), 2),
            "total_consolidations": sum(r["consolidations"] for r in sub),
        }
    out = {"summary": summary, "rows": rows}
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("[Suite A]", json.dumps(summary, indent=2), flush=True)
    return out


# ---- Suite B: Continuous Online Neural Adaptation Under Unseen Sensor Drift ----

def run_suite_b(base_ckpt, out_path):
    # Prebuild untouched retention evaluation sets
    g_eval = torch.Generator().manual_seed(9100)
    ret_sets = {}
    for name in ("pilot", "moderate", "stress"):
        ids = torch.randint(256, (1024,), generator=g_eval)
        ret_sets[name] = (sensor_drifted(ids, g_eval, name), ids)

    # Unseen drift trajectories: 4 seeds of gain_crosstalk + 4 seeds of sign_shear (fast GPU budget)
    configs = [
        ("gain_crosstalk", list(range(7401, 7405))),
        ("sign_shear", list(range(7421, 7425))),
    ]
    modes = ("frozen", "naive_online", "replay_only", "xavier6_consolidated")
    results = {}

    for drift_name, seeds in configs:
        mode_rows = {m: [] for m in modes}
        for seed in seeds:
            laws = [make_familiar_law(seed, 0), make_familiar_law(seed, 1), make_familiar_law(seed, 0)]
            lengths = [320, 720, 320]
            states, actions, _ = _roll_phases(laws, lengths, seed, skip_prob=0.03)
            g = torch.Generator().manual_seed(seed + 500)
            views = []
            # Phase 0: moderate, Phase 1: unseen drift!, Phase 2: return moderate
            p_regimes = ["moderate", drift_name, "moderate"]
            cur = 0
            for idx_p, n in enumerate(lengths):
                end = cur + n + (1 if idx_p == len(lengths) - 1 else 0)
                st_slice = torch.tensor(states[cur:end])
                views.append(sensor_drifted(st_slice, g, p_regimes[idx_p]))
                cur = end
            all_views = torch.cat(views, dim=0)
            assert len(all_views) == len(states)

            for mode in modes:
                agent = Xavier6.load(base_ckpt, "cuda")
                # Suite B isolates neural sensor-drift adaptation on familiar worlds.
                agent.tracker.use_neural_fallback = False
                valid = agent.learner.memory.answers >= 0
                old_v = agent.learner.memory.views[valid].clone()
                old_y = agent.learner.memory.answers[valid].long().clone()
                gp = torch.Generator().manual_seed(9150)
                pil_y = torch.randint(256, (512,), generator=gp)
                pil_v = sensor_drifted(pil_y, gp, "pilot")
                agent.set_anchors(torch.cat([old_v, pil_v]), torch.cat([old_y, pil_y]))
                ret_sets["archive"] = (old_v, old_y)

                # Pre-stream anchor scores
                pre_ret = {
                    k: agent.unified._exact_acc(v, y) for k, (v, y) in ret_sets.items()
                }
                agent.observe(all_views[0], online_learn=False)
                phase2_hits_first = 0
                phase2_hits_second = 0
                phase2_start = lengths[0]
                phase2_mid = lengths[0] + lengths[1] // 2
                phase2_end = lengths[0] + lengths[1]
                phase3_hits = 0
                world_hits = 0
                world_ans = 0

                for j, a in enumerate(actions):
                    # Prediction before observing step j+1
                    prev_s = agent.tracker.previous
                    pred_next = None if agent.tracker.table is None else int(agent.tracker.table[prev_s, a])
                    if pred_next is not None:
                        world_ans += 1
                        world_hits += int(pred_next == states[j + 1])

                    agent.observe(
                        all_views[j + 1],
                        a,
                        online_learn=(mode != "frozen"),
                        online_mode=mode,
                        online_lr=3.5e-4,
                    )
                    # Record live decode accuracy of the just-observed frame (never seen by labels!)
                    st_dec = agent.tracker.previous
                    ok = int(st_dec == states[j + 1])
                    step = j + 1
                    if phase2_start < step <= phase2_mid:
                        phase2_hits_first += ok
                    elif phase2_mid < step <= phase2_end:
                        phase2_hits_second += ok
                    elif step > phase2_end:
                        phase3_hits += ok

                post_ret = {
                    k: agent.unified._exact_acc(v, y) for k, (v, y) in ret_sets.items()
                }
                mode_rows[mode].append({
                    "seed": seed,
                    "drift_first_half": phase2_hits_first,
                    "drift_first_n": phase2_mid - phase2_start,
                    "drift_second_half": phase2_hits_second,
                    "drift_second_n": phase2_end - phase2_mid,
                    "drift_total_pct": round(100.0 * (phase2_hits_first + phase2_hits_second) / lengths[1], 2),
                    "drift_gain_pp": round(
                        100.0 * (
                            phase2_hits_second / (phase2_end - phase2_mid)
                            - phase2_hits_first / (phase2_mid - phase2_start)
                        ),
                        2,
                    ),
                    "phase3_moderate_pct": round(100.0 * phase3_hits / lengths[2], 2),
                    "world_actual_pct": round(100.0 * world_hits / max(1, world_ans), 2),
                    "pre_ret": pre_ret,
                    "post_ret": post_ret,
                    "ret_delta": {k: post_ret[k] - pre_ret[k] for k in pre_ret},
                    "online_stats": dict(agent.unified.online_stats),
                    "pseudo_accepted": agent.online_pseudo_accepted,
                    "pseudo_rejected_world": agent.online_pseudo_rejected_world,
                })
                agent.unified.close()
                del agent
                torch.cuda.empty_cache()

        agg = {}
        for mode in modes:
            rs = mode_rows[mode]
            agg[mode] = {
                "mean_drift_first_pct": round(statistics.mean(100.0 * r["drift_first_half"] / r["drift_first_n"] for r in rs), 2),
                "mean_drift_second_pct": round(statistics.mean(100.0 * r["drift_second_half"] / r["drift_second_n"] for r in rs), 2),
                "mean_drift_gain_pp": round(statistics.mean(r["drift_gain_pp"] for r in rs), 2),
                "mean_phase3_moderate_pct": round(statistics.mean(r["phase3_moderate_pct"] for r in rs), 2),
                "mean_world_actual_pct": round(statistics.mean(r["world_actual_pct"] for r in rs), 2),
                "mean_ret_delta": {
                    k: round(statistics.mean(r["ret_delta"][k] for r in rs), 2)
                    for k in ("pilot", "archive", "moderate", "stress")
                },
                "mean_post_ret": {
                    k: round(statistics.mean(r["post_ret"][k] for r in rs), 1)
                    for k in ("pilot", "archive", "moderate", "stress")
                },
                "mean_updates": round(statistics.mean(r["online_stats"]["updates"] for r in rs), 1),
                "mean_consolidations": round(statistics.mean(r["online_stats"]["consolidations"] for r in rs), 1),
                "mean_rollbacks": round(statistics.mean(r["online_stats"]["rollbacks"] for r in rs), 1),
                "mean_pseudo_accepted": round(statistics.mean(r["pseudo_accepted"] for r in rs), 1),
                "mean_pseudo_rejected_world": round(statistics.mean(r["pseudo_rejected_world"] for r in rs), 1),
            }
        results[drift_name] = {"summary": agg, "rows": mode_rows}
        print(f"[Suite B: {drift_name}]", json.dumps(agg, indent=2), flush=True)

    out_path.write_text(json.dumps(results, indent=2) + "\n")
    return results


# ---- Suite C: Long-Horizon Memory Consolidation Beyond 16 Worlds ----

@torch.no_grad()
def run_suite_c(agent, out_path):
    rows = []
    for seed in range(7501, 7505):
        # 20 distinct worlds W0..W19 + 4 delayed returns (W0, W5, W12, W19) = 24 phases!
        distinct = [make_familiar_law(seed, i) for i in range(20)]
        schedule = list(range(20)) + [0, 5, 12, 19]
        lengths = [400] * 24
        states, actions, phases = _roll_phases([distinct[i] for i in schedule], lengths, seed, skip_prob=0.03)
        x = sensor_drifted(torch.tensor(states), torch.Generator().manual_seed(seed + 1200), "moderate")
        codes = torch.cat([agent.unified.decode(b.cuda())[0].cpu() for b in x.split(256)]).tolist()

        for label, mk in (
            ("xavier5_limit16", lambda: Tracker5(robust=True)),
            ("xavier6_cap64", lambda: Tracker6(capacity=64, robust=True, use_neural_fallback=False)),
        ):
            t = mk()
            t.previous = codes[0]
            full_refusals = 0
            samples = []
            for j, a in enumerate(actions):
                ev = t.update(a, codes[j + 1])
                if ev == "full":
                    full_refusals += 1
                samples.append(None if t.table is None else t.table)
            rec = []
            for start, n, truth in phases:
                r = next(
                    (
                        idx_t - start + 1
                        for idx_t in range(start, start + n)
                        if samples[idx_t] is not None and (samples[idx_t] == truth).mean() >= 0.98
                    ),
                    None,
                )
                rec.append(r)
            late_rec = [r for r in rec[16:20] if r is not None]
            return_rec = [r for r in rec[20:24] if r is not None]
            rows.append({
                "seed": seed,
                "tracker": label,
                "recovered_total": sum(x is not None for x in rec),
                "total_phases": len(rec),
                "worlds_17_to_20_recovered": len(late_rec),
                "delayed_returns_recovered": len(return_rec),
                "delayed_return_latencies": rec[20:24],
                "full_refusals": full_refusals,
                "slots_used": len(t.models),
                "consolidations": getattr(t, "consolidations", 0),
                "evictions": getattr(t, "evictions", 0),
            })

    summary = {}
    for label in ("xavier5_limit16", "xavier6_cap64"):
        sub = [r for r in rows if r["tracker"] == label]
        all_ret = [lat for r in sub for lat in r["delayed_return_latencies"] if lat is not None]
        summary[label] = {
            "recovered_phases": f"{sum(r['recovered_total'] for r in sub)}/{sum(r['total_phases'] for r in sub)}",
            "worlds_17_to_20_recovered": f"{sum(r['worlds_17_to_20_recovered'] for r in sub)}/{4 * len(sub)}",
            "delayed_returns_recovered": f"{sum(r['delayed_returns_recovered'] for r in sub)}/{4 * len(sub)}",
            "delayed_return_median_steps": statistics.median(all_ret) if all_ret else None,
            "total_full_refusals": sum(r["full_refusals"] for r in sub),
            "mean_slots_used": round(statistics.mean(r["slots_used"] for r in sub), 2),
            "total_consolidations": sum(r["consolidations"] for r in sub),
        }
    out = {"summary": summary, "rows": rows}
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("[Suite C]", json.dumps(summary, indent=2), flush=True)
    return out


# ---- Suite D: Recovery From Genuinely Unfamiliar World Rules ----

@torch.no_grad()
def run_suite_d(agent, out_path):
    families = ("xor_parity", "coupled_swap_copy", "majority_3bit", "nibble_rotate_add")
    modes = ("xavier5_sparse_only", "rolling_neural", "xavier6_hybrid")
    rows = []

    for fam in families:
        for seed in range(7601, 7605):
            fam_a = make_familiar_law(seed, 0)
            fam_b = make_familiar_law(seed, 1)
            unfam = make_unfamiliar_law(fam, seed)
            lengths = [420, 560, 420, 560]
            states, actions, phases = _roll_phases([fam_a, unfam, fam_b, unfam], lengths, seed, skip_prob=0.03)
            x = sensor_drifted(torch.tensor(states), torch.Generator().manual_seed(seed + 1500), "moderate")
            codes = torch.cat([agent.unified.decode(b.cuda())[0].cpu() for b in x.split(256)]).tolist()

            for mode in modes:
                t6 = Tracker6(
                    use_neural_fallback=(mode == "xavier6_hybrid"),
                    device="cuda",
                    neural_steps=200,
                )
                t6.previous = codes[0]
                window = []
                rolling_tbl = None
                samples = []
                neural_acq = 0
                events = []
                for j, a in enumerate(actions):
                    if mode == "rolling_neural":
                        cur_tbl = rolling_tbl
                        pred = None if cur_tbl is None else int(cur_tbl[codes[j], a])
                        window.append((codes[j], a, codes[j + 1]))
                        window = window[-240:]
                        if (j + 1) % 32 == 0 and len(window) >= 128:
                            with torch.enable_grad():
                                dyn = GeneralNeuralDynamics()
                                if dyn.fit_transitions(window, device="cuda", steps=200):
                                    rolling_tbl = dyn.render_table()
                        samples.append((pred, rolling_tbl))
                    else:
                        pred = None if t6.table is None else int(t6.table[codes[j], a])
                        with torch.enable_grad():
                            ev = t6.update(a, codes[j + 1])
                        if ev in ("repair_neural", "recall", "acquire", "repair", "consolidate"):
                            events.append([j + 1, ev])
                        samples.append((pred, t6.table))

                pstats = []
                for idx_p, (start, n, truth) in enumerate(phases):
                    end = start + n
                    hits = ans = 0
                    for idx_t in range(start, end):
                        p = samples[idx_t][0]
                        if p is not None:
                            ans += 1
                            hits += int(p == int(truth[codes[idx_t], actions[idx_t]]))
                    tbl = samples[end - 1][1]
                    edge_frac = 0.0 if tbl is None else float((tbl == truth).mean())
                    rec95 = next(
                        (
                            idx_t - start + 1
                            for idx_t in range(start, end)
                            if samples[idx_t][1] is not None and (samples[idx_t][1] == truth).mean() >= 0.95
                        ),
                        None,
                    )
                    rec98 = next(
                        (
                            idx_t - start + 1
                            for idx_t in range(start, end)
                            if samples[idx_t][1] is not None and (samples[idx_t][1] == truth).mean() >= 0.98
                        ),
                        None,
                    )
                    pstats.append({
                        "phase_idx": idx_p,
                        "is_unfamiliar": idx_p in (1, 3),
                        "correct": hits,
                        "answered": ans,
                        "final_edges": 0 if tbl is None else int((tbl == truth).sum()),
                        "final_edge_frac": round(edge_frac, 4),
                        "recovery_95": rec95,
                        "recovery_98": rec98,
                        "events": [e for e in events if start < e[0] <= end],
                    })
                rows.append({
                    "family": fam,
                    "held_out": fam == "nibble_rotate_add",
                    "seed": seed,
                    "mode": mode,
                    "neural_acquisitions": t6.neural_acquisitions if mode == "xavier6_hybrid" else 0,
                    "phases": pstats,
                })

    summary = {}
    for fam in families:
        summary[fam] = {}
        for mode in modes:
            sub = [r for r in rows if r["family"] == fam and r["mode"] == mode]
            p1 = [r["phases"][1] for r in sub]
            p3 = [r["phases"][3] for r in sub]
            fam_p = [r["phases"][i] for r in sub for i in (0, 2)]
            ret_lats = [p["recovery_95"] for p in p3 if p["recovery_95"] is not None]
            summary[fam][mode] = {
                "unfam_p1_mean_edges": round(statistics.mean(p["final_edges"] for p in p1), 1),
                "unfam_p1_edge_pct": round(100.0 * statistics.mean(p["final_edge_frac"] for p in p1), 2),
                "unfam_p1_rec95": f"{sum(p['recovery_95'] is not None for p in p1)}/{len(p1)}",
                "unfam_p1_rec98": f"{sum(p['recovery_98'] is not None for p in p1)}/{len(p1)}",
                "unfam_p3_mean_edges": round(statistics.mean(p["final_edges"] for p in p3), 1),
                "unfam_p3_rec95": f"{sum(p['recovery_95'] is not None for p in p3)}/{len(p3)}",
                "unfam_p3_median_lat95": statistics.median(ret_lats) if ret_lats else None,
                "familiar_edge_pct": round(100.0 * statistics.mean(p["final_edge_frac"] for p in fam_p), 2),
                "total_neural_acqs": sum(r["neural_acquisitions"] for r in sub),
            }
    out = {"summary": summary, "rows": rows}
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("[Suite D]", json.dumps(summary, indent=2), flush=True)
    return out


def main(base_ckpt, x6_ckpt, out_dir, *flags):
    out_dir.mkdir(parents=True, exist_ok=True)
    if "--only-b" in flags:
        run_suite_b(x6_ckpt, out_dir / "online_drift.json")
        return
    agent = Xavier6.load(x6_ckpt, "cuda")
    run_suite_a(agent, out_dir / "results.json")
    run_suite_c(agent, out_dir / "long_memory.json")
    run_suite_d(agent, out_dir / "unfamiliar_rules.json")
    agent.unified.close()
    del agent
    torch.cuda.empty_cache()
    run_suite_b(x6_ckpt, out_dir / "online_drift.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
