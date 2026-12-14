"""Stage S4: General program learning reconstructed from first principles (zero fixed-XOR shortcut)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from . import SEEDS
from .models import RegisterSlotExecutor

REGISTERS = tuple("abcdef")
OPS = ("copy", "swap", "if", "not", "xor", "and", "or")


def jobs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Compare flat GRU baseline vs RegisterSlotExecutor across learning rules & sham
    configs = (
        ("gru_endpoint", "gru", "endpoint_ce"),
        ("gru_intermediate", "gru", "intermediate_sup"),
        ("slot_endpoint", "slot", "endpoint_ce"),
        ("slot_intermediate", "slot", "intermediate_sup"),
        ("slot_counterfactual", "slot", "counterfactual_margin"),
        ("slot_corrective", "slot", "error_driven_corrective"),
        ("slot_sham_intermediate", "slot", "sham_shuffled_intermediate"),
        ("slot_subroutines", "slot", "error_driven_corrective"),
        ("slot_depth_extrap", "slot", "error_driven_corrective"),
    )
    for arm, arch, rule in configs:
        for seed in SEEDS:
            rows.append(
                {
                    "id": f"S4-{arm}-s{seed}",
                    "worker": "programs",
                    "stage": "S4_programs",
                    "arm": arm,
                    "arch": arch,
                    "learning_rule": rule,
                    "seed": seed,
                    "updates": 512,
                    "profile_group": "S_PROG",
                }
            )
    return rows


def interpret(regs: Mapping[str, int], ops: Sequence[tuple], query: str) -> tuple[int, list[dict[str, int]]]:
    state = dict(regs)
    traj = [dict(state)]
    for op, *args in ops:
        if op == "copy":
            state[args[0]] = state[args[1]]
        elif op == "swap":
            state[args[0]], state[args[1]] = state[args[1]], state[args[0]]
        elif op == "if":
            state[args[0]] = state[args[1]] if state[args[2]] else state[args[3]]
        elif op == "not":
            state[args[0]] = 1 - state[args[0]]
        elif op == "xor":
            state[args[0]] ^= state[args[1]]
        elif op == "and":
            state[args[0]] &= state[args[1]]
        elif op == "or":
            state[args[0]] |= state[args[1]]
        else:
            raise ValueError(f"unknown op: {op}")
        traj.append(dict(state))
    return state[query], traj


def backward_solve(regs: Mapping[str, int], ops: Sequence[tuple], query: str) -> int:
    """Independent backward symbolic resolver."""
    def val(reg: str, before: int) -> int:
        for i in range(before - 1, -1, -1):
            op, *args = ops[i]
            if op == "swap":
                if reg == args[0]:
                    return val(args[1], i)
                if reg == args[1]:
                    return val(args[0], i)
            elif op == "copy" and reg == args[0]:
                return val(args[1], i)
            elif op == "if" and reg == args[0]:
                return val(args[1] if val(args[2], i) else args[3], i)
            elif op == "not" and reg == args[0]:
                return 1 - val(reg, i)
            elif op == "xor" and reg == args[0]:
                return val(reg, i) ^ val(args[1], i)
            elif op == "and" and reg == args[0]:
                return val(reg, i) & val(args[1], i)
            elif op == "or" and reg == args[0]:
                return val(reg, i) | val(args[1], i)
        return int(regs[reg])

    return val(query, len(ops))


def _sample_ops(rng: random.Random, n_ops: int, *, active_regs: Sequence[str], query: str, include_subroutine: bool) -> list[tuple]:
    ops: list[tuple] = []
    pool = list(active_regs)
    if include_subroutine and n_ops >= 3:
        p1, q1, r1 = rng.sample(pool, 3)
        ops.extend([("copy", p1, q1), ("xor", p1, r1)])
    while len(ops) < n_ops - 1:
        op = rng.choice(OPS)
        if op == "not":
            ops.append((op, rng.choice(pool)))
        elif op == "if" and len(pool) >= 4:
            x, y, flag, alt = rng.sample(pool, 4)
            ops.append((op, x, y, flag, alt))
        else:
            x, y = rng.sample(pool, 2)
            ops.append((op, x, y if op != "if" else x))
            if op == "if":
                ops.pop()
                ops.append(("xor", x, y))
    # Randomized final operation touching query and a previously modified register (eliminates last_op_only shortcut)
    final_op = rng.choice(("copy", "swap", "xor", "and", "or", "if"))
    others = [r for r in pool if r != query]
    y = rng.choice(others)
    # Guarantee both query and y undergo non-trivial prior transformation
    if len(ops) >= 2:
        ops[-2] = ("xor", y, rng.choice([r for r in pool if r != y]))
        ops[-1] = ("not", query) if rng.random() < 0.5 else ("xor", query, rng.choice([r for r in pool if r not in (query, y)]))
    if final_op == "if" and len(others) >= 3:
        y2, flag, alt = rng.sample(others, 3)
        ops.append(("if", query, y2, flag, alt))
    else:
        ops.append((final_op, query, y))
    return ops[:n_ops]


def generate_program_families(
    seed: int,
    families: int,
    *,
    min_ops: int = 3,
    max_ops: int = 7,
    panel: str = "train",
    include_subroutines: bool = False,
) -> list[dict[str, Any]]:
    """Build 4-way causal counterfactual program families with zero final-XOR motif."""
    if panel not in {"train", "dev", "test", "extrap"}:
        raise ValueError(panel)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    active = list(REGISTERS[:5])  # register 'f' reserved as guaranteed unused control register
    for fi in range(families):
        for _ in range(2000):
            n_ops = rng.randint(min_ops, max_ops)
            query = rng.choice(active)
            ops = _sample_ops(rng, n_ops, active_regs=active, query=query, include_subroutine=include_subroutines)
            skeleton = [op[0] for op in ops]
            bucket = hashlib.sha256(json.dumps(skeleton).encode()).digest()[0] % 10
            target_panel = "test" if bucket == 0 else ("dev" if bucket == 1 else "train")
            if panel == "extrap" or min_ops == max_ops == 1 or target_panel == panel:
                # Find a counterfactual input/op intervention that actually flips the answer
                base_regs = {r: rng.randrange(2) for r in REGISTERS}
                base_ans, _ = interpret(base_regs, ops, query)
                flipped_regs = None
                for cand_reg in active:
                    trial = dict(base_regs)
                    trial[cand_reg] ^= 1
                    cand_ans, _ = interpret(trial, ops, query)
                    if cand_ans != base_ans:
                        flipped_regs = trial
                        break
                if flipped_regs is not None:
                    break
        else:
            raise ValueError(f"failed to sample valid counterfactual family for {panel}")

        # 4 matched variants:
        # 0: base
        # 1: superficial change (flip unused 'f'), answer unchanged
        # 2: causal flip (flip active register), answer changed
        # 3: both unused 'f' and causal flip, answer changed
        v_list = [
            (False, False, dict(base_regs)),
            (True, False, {**base_regs, "f": base_regs["f"] ^ 1}),
            (False, True, dict(flipped_regs)),
            (True, True, {**flipped_regs, "f": flipped_regs["f"] ^ 1}),
        ]
        for sup_ch, ans_ch, v_regs in v_list:
            ans, traj = interpret(v_regs, ops, query)
            b_ans = backward_solve(v_regs, ops, query)
            if ans != b_ans:
                raise ValueError("forward/backward interpreter disagreement")
            rows.append(
                {
                    "family": fi,
                    "superficial_changed": sup_ch,
                    "answer_changed": ans_ch,
                    "registers": v_regs,
                    "operations": ops,
                    "query": query,
                    "expected": ans,
                    "trajectory": traj,
                }
            )
    return rows


def evaluate_shortcuts(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Evaluate strong shortcut baselines; all must stay <= 0.35 complete families on S4."""
    by_fam: dict[int, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_fam.setdefault(int(r["family"]), []).append(r)

    def fam_acc(pred_fn) -> float:
        wins = 0
        for fam in by_fam.values():
            if all(pred_fn(case) == case["expected"] for case in fam):
                wins += 1
        return wins / max(1, len(by_fam))

    def last_op_pred(case: Mapping[str, Any]) -> int:
        op, *args = case["operations"][-1]
        regs = case["registers"]
        q = case["query"]
        if op == "not":
            return 1 - regs[q]
        if op == "copy":
            return regs[args[1]]
        if op == "xor":
            return regs[q] ^ regs[args[1]]
        if op == "and":
            return regs[q] & regs[args[1]]
        if op == "or":
            return regs[q] | regs[args[1]]
        if op == "swap":
            return regs[args[1]] if args[0] == q else regs[args[0]]
        return regs[q]

    return {
        "init_query": fam_acc(lambda c: c["registers"][c["query"]]),
        "init_query_xor_f": fam_acc(lambda c: c["registers"][c["query"]] ^ c["registers"]["f"]),
        "majority_bit": fam_acc(lambda c: int(sum(c["registers"].values()) >= 3)),
        "last_op_only": fam_acc(last_op_pred),
    }


def _vocab() -> dict[str, int]:
    v = {f"reg:{r}": i for i, r in enumerate(REGISTERS)}
    for b in (0, 1):
        v[f"bit:{b}"] = len(v)
    for op in OPS:
        v[f"op:{op}"] = len(v)
    return v


_VOCAB = _vocab()


def encode_program(row: Mapping[str, Any]) -> tuple[list[int], list[float], int]:
    ids: list[int] = []
    for r in REGISTERS:
        ids.extend([_VOCAB[f"reg:{r}"], _VOCAB[f"bit:{row['registers'][r]}"]])
    for op, *args in row["operations"]:
        ids.append(_VOCAB[f"op:{op}"])
        ids.extend(_VOCAB[f"reg:{a}"] for a in args)
    ids.append(_VOCAB[f"reg:{row['query']}"])
    init_bits = [float(row["registers"][r]) for r in REGISTERS]
    q_idx = REGISTERS.index(row["query"])
    return ids, init_bits, q_idx


class _FlatGRUProgram(nn.Module):
    def __init__(self, vocab_size: int = 32, width: int = 64, seed: int = 7) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(vocab_size, width)
        self.rnn = nn.GRU(width, width, batch_first=True)
        self.answer = nn.Linear(width, 2)
        self.state = nn.Linear(width, 12)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor, init_bits: torch.Tensor, query_idx: torch.Tensor):
        h, _ = self.rnn(self.emb(tokens))
        last = h[torch.arange(tokens.shape[0], device=tokens.device), (lengths - 1).clamp_min(0)]
        return {"answer_logits": self.answer(last), "reg_logits": self.state(last).view(tokens.shape[0], 6, 2)}


def _eval_program_panel(model: nn.Module, rows: list[dict[str, Any]], dev: torch.device) -> tuple[float, float]:
    model.eval()
    by_fam: dict[int, list[bool]] = {}
    case_correct = 0
    with torch.no_grad():
        for offset in range(0, len(rows), 32):
            batch = rows[offset : offset + 32]
            tok_l, init_l, q_l = zip(*(encode_program(r) for r in batch))
            seqs = [torch.tensor(t, device=dev, dtype=torch.long) for t in tok_l]
            x = pad_sequence(seqs, batch_first=True)
            lens = torch.tensor([len(s) for s in seqs], device=dev, dtype=torch.long)
            ib = torch.tensor(init_l, device=dev, dtype=torch.float32)
            qi = torch.tensor(q_l, device=dev, dtype=torch.long)
            out = model(x, lens, ib, qi)
            preds = out["answer_logits"].argmax(-1).cpu().tolist()
            for r, p in zip(batch, preds):
                ok = int(p) == int(r["expected"])
                case_correct += int(ok)
                by_fam.setdefault(int(r["family"]), []).append(ok)
    fam_acc = sum(all(v) for v in by_fam.values()) / max(1, len(by_fam))
    return fam_acc, case_correct / max(1, len(rows))


def run(job: Mapping[str, Any], output: Path, device: str) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    arch = str(job.get("arch", "slot"))
    rule = str(job.get("learning_rule", "error_driven_corrective"))
    dev = torch.device(device)
    torch.manual_seed(seed)
    random.seed(seed)

    model: nn.Module = (
        RegisterSlotExecutor(vocab_size=32, width=64, seed=seed)
        if arch == "slot"
        else _FlatGRUProgram(vocab_size=32, width=64, seed=seed)
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    n_fams = 8 if canary else 128
    train_rows = generate_program_families(
        seed + 11, n_fams, min_ops=2, max_ops=6, panel="train", include_subroutines=(arm == "slot_subroutines")
    )
    dev_rows = generate_program_families(seed + 22, 8 if canary else 64, min_ops=3, max_ops=7, panel="dev")
    extrap_rows = generate_program_families(seed + 33, 8 if canary else 64, min_ops=8, max_ops=10, panel="extrap")

    shortcuts = evaluate_shortcuts(dev_rows)
    updates = 2 if canary else int(job.get("updates", 512))
    rng = random.Random(seed + 505)
    t0 = time.perf_counter()

    for step in range(updates):
        # Sample complete 4-variant families so counterfactual rules have matched pairs
        fam_ids = sorted({int(r["family"]) for r in train_rows})
        chosen = rng.sample(fam_ids, min(4 if canary else 8, len(fam_ids)))
        batch = [r for r in train_rows if int(r["family"]) in set(chosen)]
        tok_l, init_l, q_l = zip(*(encode_program(r) for r in batch))
        seqs = [torch.tensor(t, device=dev, dtype=torch.long) for t in tok_l]
        x = pad_sequence(seqs, batch_first=True)
        lens = torch.tensor([len(s) for s in seqs], device=dev, dtype=torch.long)
        ib = torch.tensor(init_l, device=dev, dtype=torch.float32)
        qi = torch.tensor(q_l, device=dev, dtype=torch.long)
        y = torch.tensor([int(r["expected"]) for r in batch], device=dev, dtype=torch.long)
        final_regs = torch.tensor(
            [[int(r["trajectory"][-1][reg]) for reg in REGISTERS] for r in batch],
            device=dev,
            dtype=torch.long,
        )

        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(x, lens, ib, qi)
        loss = F.cross_entropy(out["answer_logits"], y)

        if rule == "intermediate_sup":
            loss = loss + 0.5 * F.cross_entropy(out["reg_logits"].view(-1, 2), final_regs.view(-1))
        elif rule == "sham_shuffled_intermediate":
            perm = torch.randperm(final_regs.shape[0], device=dev)
            loss = loss + 0.5 * F.cross_entropy(out["reg_logits"].view(-1, 2), final_regs[perm].view(-1))
        elif rule == "counterfactual_margin":
            # Contrast superficial-invariant pairs vs answer-changed pairs
            p_ans = F.softmax(out["answer_logits"], dim=-1)[:, 1]
            # Every 4 rows belong to one family [base, sup_only, ans_flip, both]
            if len(batch) >= 4 and len(batch) % 4 == 0:
                p_g = p_ans.view(-1, 4)
                inv_pen = (p_g[:, 0] - p_g[:, 1]).square().mean()
                flip_pen = F.relu(0.5 - (p_g[:, 0] - p_g[:, 2]).abs()).mean()
                loss = loss + 0.5 * (inv_pen + flip_pen)
        elif rule == "error_driven_corrective":
            with torch.no_grad():
                wrong = (out["answer_logits"].argmax(-1) != y).float()
                weights = 1.0 + 2.0 * wrong
            ce_vec = F.cross_entropy(out["answer_logits"], y, reduction="none")
            loss = (ce_vec * weights).mean() + 0.5 * F.cross_entropy(out["reg_logits"].view(-1, 2), final_regs.view(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    dev_fam, dev_case = _eval_program_panel(model, dev_rows, dev)
    extrap_fam, extrap_case = _eval_program_panel(model, extrap_rows, dev)
    lesion_fam = dev_fam
    if hasattr(model, "ablate_mechanism"):
        with model.ablate_mechanism("bypass_slots"):
            lesion_fam, _ = _eval_program_panel(model, dev_rows, dev)

    ckpt = output / f"{job['id']}.pt"
    torch.save({"job_id": job["id"], "model": model.state_dict(), "arm": arm, "seed": seed}, ckpt)

    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "arch": arch,
        "learning_rule": rule,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "updates_completed": updates,
        "dev_complete_family": dev_fam,
        "dev_case_accuracy": dev_case,
        "extrap_complete_family": extrap_fam,
        "extrap_case_accuracy": extrap_case,
        "slot_lesion_drop": dev_fam - lesion_fam,
        "shortcuts_dev": shortcuts,
        "checkpoint": str(ckpt),
        "elapsed_seconds": time.perf_counter() - t0,
    }
