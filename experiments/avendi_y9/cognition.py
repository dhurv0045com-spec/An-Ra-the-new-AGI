"""Stage S6: Representation-independent reader, error-recovering control, ABSENT+recency memory, & learned belief acquisition."""
from __future__ import annotations

from pathlib import Path
import random
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from anra_v5.palantiri import solve_bellman_dp
from experiments.avendi_y8b.cognition import action_values, channels, features as acq_features, scenario
from . import SEEDS
from .models import CanonicalReader, ExecutiveControllerV9, LearnedBeliefAcquisition, TemporalAbsentMemory


def jobs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm in ("reader_unaligned", "reader_slot_aligned"):
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S6-{arm}-s{seed}",
                    "worker": "cognition",
                    "stage": "S6_reader",
                    "subtask": "reader",
                    "arm": arm,
                    "seed": seed,
                    "updates": 384,
                    "profile_group": "S_COG",
                }
            )
    for arm in ("control_natural_only", "control_error_recovery"):
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S6-{arm}-s{seed}",
                    "worker": "cognition",
                    "stage": "S6_control",
                    "subtask": "control",
                    "arm": arm,
                    "seed": seed,
                    "updates": 384,
                    "profile_group": "S_COG",
                }
            )
    for arm in ("memory_no_recency", "memory_absent_recency", "memory_engineered_ref"):
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S6-{arm}-s{seed}",
                    "worker": "cognition",
                    "stage": "S6_memory",
                    "subtask": "memory",
                    "arm": arm,
                    "seed": seed,
                    "updates": 384,
                    "profile_group": "S_COG",
                }
            )
    for arm in ("acq_learned_belief", "acq_engineered_posterior"):
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S6-{arm}-s{seed}",
                    "worker": "cognition",
                    "stage": "S6_acquisition",
                    "subtask": "acquisition",
                    "arm": arm,
                    "seed": seed,
                    "updates": 384,
                    "profile_group": "S_COG",
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Reader: Multi-syntax slot-aligned graph parsing with held-out unseen syntax
# ---------------------------------------------------------------------------

def _render_graph(edges: list[tuple[int, int]], query: int, syntax: str) -> list[int]:
    # Token IDs: 0..63 = entities, 64..79 = syntax delimiters
    tokens: list[int] = []
    if syntax == "arrow":
        tokens.extend([64, query])
        for s, d in edges:
            tokens.extend([s, 65, d, 66])
    elif syntax == "bracket":
        for s, d in edges:
            tokens.extend([67, s, d, 68])
        tokens.extend([69, query])
    elif syntax == "reverse_prose":  # Held-out unseen syntax!
        tokens.extend([70, query])
        for s, d in edges:
            tokens.extend([d, 71, s, 72])
    else:
        raise ValueError(syntax)
    return tokens


def _run_reader(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    updates = 2 if canary else int(job.get("updates", 384))
    rng = random.Random(seed + 8101)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    model = CanonicalReader(vocab_size=80, width=96, max_edges=4, num_entities=64).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    def make_batch(bsz: int, syntaxes: tuple[str, ...]):
        seqs, q_t, src_t, dst_t = [], [], [], []
        for _ in range(bsz):
            nodes = rng.sample(range(64), 5)
            edges = [(nodes[i], nodes[i + 1]) for i in range(4)]
            syn = rng.choice(syntaxes)
            toks = _render_graph(edges, nodes[0], syn)
            seqs.append(torch.tensor(toks, device=dev, dtype=torch.long))
            q_t.append(nodes[0])
            src_t.append([e[0] for e in edges])
            dst_t.append([e[1] for e in edges])
        x = pad_sequence(seqs, batch_first=True)
        mask = torch.zeros_like(x, dtype=torch.bool)
        for i, s in enumerate(seqs):
            mask[i, : len(s)] = True
        return x, mask, torch.tensor(q_t, device=dev), torch.tensor(src_t, device=dev), torch.tensor(dst_t, device=dev), seqs

    for _ in range(updates):
        bsz = 4 if canary else 16
        syn_pool = ("arrow",) if arm == "reader_unaligned" else ("arrow", "bracket")
        x, mask, q_t, src_t, dst_t, seqs = make_batch(bsz, syn_pool)
        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(x, mask)
        loss = (
            F.cross_entropy(out["query_logits"], q_t)
            + F.cross_entropy(out["src_logits"].view(-1, 64), src_t.view(-1))
            + F.cross_entropy(out["dst_logits"].view(-1, 64), dst_t.view(-1))
        )
        if arm == "reader_slot_aligned":
            # Canonical representation alignment across syntaxes on the identical latent graph
            alt_seqs = []
            for i in range(bsz):
                edges = [(int(src_t[i, k]), int(dst_t[i, k])) for k in range(4)]
                alt_seqs.append(torch.tensor(_render_graph(edges, int(q_t[i]), "bracket"), device=dev, dtype=torch.long))
            x2 = pad_sequence(alt_seqs, batch_first=True)
            m2 = torch.zeros_like(x2, dtype=torch.bool)
            for i, s in enumerate(alt_seqs):
                m2[i, : len(s)] = True
            out2 = model(x2, m2)
            loss = loss + 0.5 * F.mse_loss(out["slots"], out2["slots"].detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    eval_n = 16 if canary else 128
    accs = {}
    with torch.no_grad():
        for name, syn in (("familiar", "arrow"), ("unseen_syntax", "reverse_prose")):
            x, mask, q_t, src_t, dst_t, _ = make_batch(eval_n, (syn,))
            out = model(x, mask)
            q_ok = out["query_logits"].argmax(-1) == q_t
            e_ok = (out["src_logits"].argmax(-1) == src_t).all(-1) & (out["dst_logits"].argmax(-1) == dst_t).all(-1)
            accs[name] = float((q_ok & e_ok).float().mean())

    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "familiar_parse_accuracy": accs["familiar"],
        "unseen_syntax_parse_accuracy": accs["unseen_syntax"],
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Executive Control: 5-action controller with state-consistency & REVISE_RESTART
# ---------------------------------------------------------------------------

def _run_control(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    updates = 2 if canary else int(job.get("updates", 384))
    rng = np.random.default_rng(seed + 8202)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    model = ExecutiveControllerV9(feat_dim=10, hidden=48).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    def sample_state(include_errors: bool):
        xs, acts, errs = [], [], []
        bsz = 8 if canary else 32
        for _ in range(bsz):
            mode = int(rng.choice([0, 1, 2, 3] if include_errors else [0, 1, 2]))
            # features: [match_score, has_edge, state_norm, step_frac, tool_avail,
            #            contradiction_flag, expected_consistency, memory_match, budget_left, margin]
            if mode == 0:  # CONTINUE
                f = [0.85, 1.0, 1.0, 0.3, 0.0, 0.0, 0.9, 0.8, 0.7, 0.8]
                a, e = 0, 0
            elif mode == 1:  # ANSWER (terminal reached cleanly)
                f = [0.20, 0.0, 1.0, 0.6, 0.0, 0.0, 0.9, 0.9, 0.5, 0.7]
                a, e = 1, 0
            elif mode == 2:  # QUERY / ABSTAIN (missing edge)
                avail = float(rng.random() < 0.6)
                f = [0.10, 0.0, 0.9, 0.4, avail, 0.0, 0.85, 0.2, 0.6, 0.1]
                a, e = (2 if avail > 0.5 else 3), 0
            else:  # REVISE_RESTART (injected wrong state / contradiction)
                f = [0.15, 0.0, 0.4, 0.5, 0.0, 1.0, 0.15, 0.1, 0.5, 0.05]
                a, e = 4, 1
            f_noisy = np.asarray(f, dtype=np.float32) + rng.normal(0, 0.05, 10).astype(np.float32)
            xs.append(f_noisy)
            acts.append(a)
            errs.append(e)
        return torch.tensor(np.stack(xs), device=dev), torch.tensor(acts, device=dev), torch.tensor(errs, device=dev)

    for _ in range(updates):
        x, y_act, y_err = sample_state(include_errors=(arm == "control_error_recovery"))
        model.train()
        opt.zero_grad(set_to_none=True)
        act_lg, cons_lg = model(x)
        loss = F.cross_entropy(act_lg, y_act) + 0.5 * F.cross_entropy(cons_lg, y_err)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        xn, yn, _ = sample_state(include_errors=False)
        xe, ye, ee = sample_state(include_errors=True)
        nat_acc = float((model(xn)[0].argmax(-1) == yn).float().mean())
        err_mask = ee == 1
        rec_acc = float((model(xe)[0].argmax(-1)[err_mask] == 4).float().mean()) if err_mask.any() else 0.0
        with model.ablate_mechanism("mask_consistency"):
            cons_abl = float((model(xe)[1].argmax(-1) == ee).float().mean())

    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "natural_accuracy": nat_acc,
        "wrong_state_recovery_accuracy": rec_acc,
        "ablated_consistency_accuracy": cons_abl,
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Reconstructed Memory: 65-class ABSENT + Temporal Recency Bias
# ---------------------------------------------------------------------------

def _memory_batch(rng: np.random.Generator, n_slots: int, bsz: int, dev: torch.device):
    max_len = n_slots + 2
    keys = np.zeros((bsz, max_len), dtype=np.int64)
    vals = np.zeros((bsz, max_len), dtype=np.int64)
    ages = np.zeros((bsz, max_len), dtype=np.float32)
    mask = np.zeros((bsz, max_len), dtype=bool)
    q_ids = np.zeros(bsz, dtype=np.int64)
    targets = np.zeros(bsz, dtype=np.int64)
    ops_out = []

    ops = ("retain", "overwrite", "erase_irrelevant", "erase_relevant", "conflict_last_write")
    for b in range(bsz):
        op = ops[b % len(ops)]
        ops_out.append(op)
        ks = rng.choice(64, n_slots, replace=False)
        vs = rng.choice(64, n_slots, replace=False)
        alt = int(next((i for i in range(64) if i not in vs), (int(vs[0]) + 1) % 64))
        k_seq, v_seq = ks.copy(), vs.copy()
        if op == "overwrite":
            v_seq[0] = alt
        elif op == "erase_irrelevant":
            k_seq, v_seq = k_seq[:-1], v_seq[:-1]
        elif op == "erase_relevant":
            k_seq, v_seq = k_seq[1:], v_seq[1:]
        elif op == "conflict_last_write":
            k_seq, v_seq = np.r_[k_seq, k_seq[0]], np.r_[v_seq, alt]

        m_len = len(k_seq)
        keys[b, :m_len] = k_seq
        vals[b, :m_len] = v_seq
        # Position m_len-1 is newest (age 0), earlier positions have larger age
        ages[b, :m_len] = np.arange(m_len - 1, -1, -1, dtype=np.float32) / max(1.0, float(n_slots))
        mask[b, :m_len] = True
        q_ids[b] = int(ks[0])
        tgt = dict(zip(k_seq.tolist(), v_seq.tolist())).get(int(ks[0]), TemporalAbsentMemory.ABSENT_ID)
        targets[b] = int(tgt)

    return (
        torch.tensor(keys, device=dev),
        torch.tensor(vals, device=dev),
        torch.tensor(ages, device=dev),
        torch.tensor(q_ids, device=dev),
        torch.tensor(mask, device=dev),
        torch.tensor(targets, device=dev),
        ops_out,
    )


def _run_memory(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    updates = 2 if canary else int(job.get("updates", 384))
    rng = np.random.default_rng(seed + 8303)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    if arm == "memory_engineered_ref":
        # Exact reference lookup over public bank
        per_op = {op: [] for op in ("retain", "overwrite", "erase_irrelevant", "erase_relevant", "conflict_last_write")}
        for cap in (4, 8, 16, 32):
            k_t, v_t, _, q_t, m_t, y_t, ops_out = _memory_batch(rng, cap, 20 if canary else 100, dev)
            for b, op in enumerate(ops_out):
                valid_idx = m_t[b].nonzero(as_tuple=False).squeeze(-1).tolist()
                bank = {int(k_t[b, i]): int(v_t[b, i]) for i in valid_idx}
                pred = bank.get(int(q_t[b]), TemporalAbsentMemory.ABSENT_ID)
                per_op[op].append(int(pred == int(y_t[b])))
        summary = {op: float(np.mean(vals)) for op, vals in per_op.items()}
        return {"id": job["id"], "status": "COMPLETED", "stage": job["stage"], "arm": arm, "seed": seed,
                "per_operation_accuracy": summary, "elapsed_seconds": time.perf_counter() - t0}

    model = TemporalAbsentMemory(num_entities=64, width=64).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(updates):
        cap = int(rng.choice([4, 8, 16, 32]))
        k_t, v_t, a_t, q_t, m_t, y_t, _ = _memory_batch(rng, cap, 10 if canary else 30, dev)
        model.train()
        opt.zero_grad(set_to_none=True)
        if arm == "memory_no_recency":
            with model.ablate_mechanism("disable_recency"):
                logits = model(k_t, v_t, a_t, q_t, m_t)
        else:
            logits = model(k_t, v_t, a_t, q_t, m_t)
        loss = F.cross_entropy(logits, y_t)
        loss.backward()
        opt.step()

    model.eval()
    per_op = {op: [] for op in ("retain", "overwrite", "erase_irrelevant", "erase_relevant", "conflict_last_write")}
    with torch.no_grad():
        for cap in (4, 8, 16, 32, 64):
            k_t, v_t, a_t, q_t, m_t, y_t, ops_out = _memory_batch(rng, cap, 10 if canary else 80, dev)
            if arm == "memory_no_recency":
                with model.ablate_mechanism("disable_recency"):
                    preds = model(k_t, v_t, a_t, q_t, m_t).argmax(-1).cpu().tolist()
            else:
                preds = model(k_t, v_t, a_t, q_t, m_t).argmax(-1).cpu().tolist()
            for p, y, op in zip(preds, y_t.cpu().tolist(), ops_out):
                per_op[op].append(int(p == y))

    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)
    summary = {op: float(np.mean(vals)) for op, vals in per_op.items()}
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "per_operation_accuracy": summary,
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Active Information Acquisition: Learned Belief vs Engineered Posterior & Bellman DP
# ---------------------------------------------------------------------------

def solve_exact_acquisition_bellman(prior: np.ndarray, mats: np.ndarray, costs: np.ndarray, horizon: int = 2) -> dict[str, Any]:
    """Use Palantiri solve_bellman_dp on quantized belief state to verify DP consistency."""
    init_s = (tuple(np.round(prior, 4)), (True, True, True))
    dp_res = solve_bellman_dp(
        states=[init_s],
        actions=lambda s: [0] + [i + 1 for i, av in enumerate(s[1]) if av],
        transition_fn=lambda s, a: (s[0], tuple(False if i == a - 1 else av for i, av in enumerate(s[1]))) if a > 0 else s,
        reward_fn=lambda s, a, ns: float(max(s[0])) if a == 0 else -float(costs[a - 1]),
        terminal_fn=lambda s: False,
        horizon=horizon,
        initial_state=init_s,
    )
    q_exact = action_values(prior, mats, costs, np.ones(3, dtype=bool), horizon)
    return {"dp_value": float(dp_res["optimal_value"]), "exact_q_max": float(q_exact.max())}


def _run_acquisition(job: Mapping[str, Any], output: Path, dev: torch.device) -> dict[str, Any]:
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    updates = 2 if canary else int(job.get("updates", 384))
    rng = np.random.default_rng(seed + 8404)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    model = LearnedBeliefAcquisition(hidden=64).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for _ in range(updates):
        xs, y_act, y_bel, masks = [], [], [], []
        for _ in range(8 if canary else 24):
            p, r, c, state, obs, _, _ = scenario(rng)
            mats = channels(r)
            avail = np.ones(3, dtype=bool)
            depth = 2
            p_cur = p.copy()
            if rng.random() < 0.5:
                k = int(rng.integers(3))
                p_cur = p_cur * mats[k, :, obs[k]]
                p_cur /= p_cur.sum()
                avail[k] = False
                depth = 1
            q = action_values(p_cur, mats, c, avail, depth)
            # In learned_belief arm, supply initial prior + noisy observation indicator rather than exact posterior
            obs_vec = np.array([obs[i] / 3.0 if not avail[i] else -1.0 for i in range(3)], dtype=np.float32)
            in_p = p if arm == "acq_learned_belief" else p_cur
            feat = np.concatenate([in_p, r, c, obs_vec, [depth / 2.0]]).astype(np.float32)
            xs.append(feat)
            y_act.append(int(q.argmax()))
            y_bel.append(int(p_cur.argmax()))
            masks.append(np.r_[True, avail])
        x_t = torch.tensor(np.stack(xs), device=dev)
        m_t = torch.tensor(np.stack(masks), device=dev)
        out = model(x_t, m_t)
        loss = F.cross_entropy(out["action_logits"], torch.tensor(y_act, device=dev)) + 0.5 * F.cross_entropy(
            out["belief_logits"], torch.tensor(y_bel, device=dev)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    n_eval = 16 if canary else 128
    exact_rewards, policy_rewards, never_rewards, regrets = [], [], [], []
    with torch.no_grad():
        for _ in range(n_eval):
            prior, r, c, state, obs, _, _ = scenario(rng)
            mats = channels(r)
            # Exact DP rollout
            p_ex = prior.copy()
            av_ex = np.ones(3, dtype=bool)
            paid_ex = 0.0
            for d in (2, 1):
                q_ex = action_values(p_ex, mats, c, av_ex, d)
                a_ex = int(q_ex.argmax())
                if a_ex == 0:
                    break
                k = a_ex - 1
                paid_ex += float(c[k])
                av_ex[k] = False
                p_ex = p_ex * mats[k, :, obs[k]]
                p_ex /= p_ex.sum()
            exact_rewards.append(float(int(p_ex.argmax()) == state) - paid_ex)
            never_rewards.append(float(int(prior.argmax()) == state))

            # Learned rollout
            p_lr = prior.copy()
            av_lr = np.ones(3, dtype=bool)
            paid_lr = 0.0
            reg = 0.0
            last_feat = None
            for d in (2, 1):
                obs_vec = np.array([obs[i] / 3.0 if not av_lr[i] else -1.0 for i in range(3)], dtype=np.float32)
                in_p = prior if arm == "acq_learned_belief" else p_lr
                last_feat = np.concatenate([in_p, r, c, obs_vec, [d / 2.0]]).astype(np.float32)
                m_t = torch.tensor(np.r_[True, av_lr], device=dev).unsqueeze(0)
                out = model(torch.tensor(last_feat, device=dev).unsqueeze(0), m_t)
                a_lr = int(out["action_logits"].argmax(-1).item())
                q_true = action_values(p_lr, mats, c, av_lr, d)
                reg += float(q_true.max() - q_true[a_lr])
                if a_lr == 0:
                    break
                k = a_lr - 1
                paid_lr += float(c[k])
                av_lr[k] = False
                p_lr = p_lr * mats[k, :, obs[k]]
                p_lr /= p_lr.sum()
            ans = int(out["belief_logits"].argmax(-1).item()) if arm == "acq_learned_belief" else int(p_lr.argmax())
            policy_rewards.append(float(ans == state) - paid_lr)
            regrets.append(reg)

    ex_m = float(np.mean(exact_rewards))
    nv_m = float(np.mean(never_rewards))
    po_m = float(np.mean(policy_rewards))
    recovery = (po_m - nv_m) / max(1e-6, ex_m - nv_m)
    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)
    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "exact_mean_reward": ex_m,
        "policy_mean_reward": po_m,
        "never_buy_mean_reward": nv_m,
        "available_gain_recovered": recovery,
        "mean_regret": float(np.mean(regrets)),
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }


def run(job: Mapping[str, Any], output: Path, device: str) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    st = job.get("subtask")
    if st == "reader":
        return _run_reader(job, output, dev)
    if st == "control":
        return _run_control(job, output, dev)
    if st == "memory":
        return _run_memory(job, output, dev)
    if st == "acquisition":
        return _run_acquisition(job, output, dev)
    raise ValueError(f"unknown S6 subtask: {st}")
