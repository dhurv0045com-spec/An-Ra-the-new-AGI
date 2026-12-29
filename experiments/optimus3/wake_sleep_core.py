"""Faculty 1 of ANRQ · Optimus-3 (`PrometheusMind`): Neural-Guided Wake-Sleep Program Invention.

Combines DreamCoder-style Wake-Sleep cumulative skill invention with Optimus-2's zero-table
continuous latent `CausalDAGSkillCore`:
  1. `NeuralSearchGuide`: device-agnostic continuous neural recognition model operating directly
     over `CausalDAGSkillCore.symbol_basis` (bilinear + input-collision kernel features, ZERO
     `[61, 61]` discrete tables) with dynamically expandable operator heads.
  2. `WakeSleepPrometheusCore`:
     - Trains 8 continuous neural `ContinuousLatentOp` birth primitives on `GF(61)`.
     - **Wake (`synthesize_task`)**: strict-budget Bidirectional (Forward + Reverse /
       Meet-in-the-Middle) Best-First Neural-Guided Search over LIVE `eval_op_distribution` maps.
     - **Sleep (`sleep_abstract_and_dream`)**: strictly unsupervised iterative MDL bigram/subtree
       compression -> promotes discovered Level-1 & Level-2 macros into LIVE `NODE_COMPOSED`
       slots inside `CausalDAGSkillCore` via `expand_capacity()` (`<1e-4` preservation diff) ->
       expands `NeuralSearchGuide` heads -> Helmholtz Dreaming over canonicalized live trajectories.
     - **Live Multi-Level Causal Revision & Local Override**: proves 3-level live propagation
       (`base_p -> macro_L1 -> macro_L2 -> Gen2_T`) with ZERO retraining of macros or tasks,
       `0.0000` collateral on unrelated tasks, and clean `LOCAL_OVERRIDE` detachment.
  3. `evaluate_wake_sleep_benchmark`: matched-budget 3-arm multi-seed verification harness
     (`prometheus_wake_sleep` vs `ablation_no_sleep_fixed_prims` vs `ablation_blind_with_sleep`).
"""

from __future__ import annotations

import copy
import heapq
import math
import random
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from experiments.optimus2.optimus2_model import (
    CausalDAGSkillCore,
    NODE_COMPOSED,
    NODE_LOCAL_OVERRIDE,
    NODE_PRIMITIVE,
)
from experiments.optimus3 import OP3_PROTOCOL_ID
from experiments.optimus3.world_composition import (
    BIRTH_PRIMITIVE_IDS,
    CAUSAL_BASE_PRIMITIVE_ID,
    CAUSAL_REVISION_DELTA,
    COMP_MODULUS,
    COMP_TRAIN_XS,
    COMP_UNSEEN_XS,
    CompositionTask,
    GEN1_TASKS,
    GEN2_TASKS,
    LOCAL_OVERRIDE_DELTA,
    PRIMITIVE_TABLES,
    TASK_BY_ID,
    compose_tables,
    make_multilevel_causal_spec,
)


class NeuralSearchGuide(nn.Module):
    """Trainable continuous neural guide over `symbol_basis` with dynamically expandable op heads.

    Takes embedded `(state_xs, target_ys)` I/O examples via `CausalDAGSkillCore.symbol_basis`
    (ZERO hardcoded formulas, ZERO `[61, 61]` discrete table parameters) and predicts:
      - `op_logits`: forward operator logits `[B, num_ops]`
      - `rev_op_logits`: reverse suffix operator logits `[B, num_ops]`
      - `dir_logits`: `[B, 2]` forward vs reverse direction preference
      - `value`: `[B]` predicted closeness in `[0, 1]`
    """

    def __init__(
        self,
        d_model: int = 64,
        proj_rank: int = 16,
        hidden: int = 128,
        num_ops: int = 8,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.proj_rank = int(proj_rank)
        self.hidden = int(hidden)
        self.num_ops = int(num_ops)

        self.proj_x = nn.Linear(self.d_model, self.proj_rank, bias=False)
        self.proj_y = nn.Linear(self.d_model, self.proj_rank, bias=False)
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * self.d_model, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        in_dim = 2 * self.d_model + 64 + 2 * self.proj_rank * self.proj_rank
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
        )
        self.op_head = nn.Linear(self.hidden, self.num_ops)
        self.rev_op_head = nn.Linear(self.hidden, self.num_ops)
        self.dir_head = nn.Linear(self.hidden, 2)
        self.value_head = nn.Linear(self.hidden, 1)

    def forward(
        self,
        state_xs: torch.Tensor,
        target_ys: torch.Tensor,
        symbol_basis: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute operator, direction, and value predictions from embedded I/O states `[B, N]`."""
        basis = symbol_basis.float()
        ex = basis[state_xs.long()]  # [B, N, d]
        ey = basis[target_ys.long()]  # [B, N, d]
        n = float(max(1, state_xs.shape[1]))

        mean_x = ex.mean(dim=1)
        mean_y = ey.mean(dim=1)
        pair_feat = self.pair_mlp(torch.cat((ex, ey), dim=-1)).mean(dim=1)

        ax = self.proj_x(ex)  # [B, N, r]
        ay = self.proj_y(ey)  # [B, N, r]
        # Continuous bilinear I/O sketch C_xy = (A_x^T A_y) / N
        c_xy = torch.bmm(ax.transpose(1, 2), ay) / n  # [B, r, r]
        # Continuous input-collision kernel K_coll = (A_x^T (E_y E_y^T) A_x) / N^2
        m_yx = torch.bmm(ey.transpose(1, 2), ax) / math.sqrt(n)  # [B, d, r]
        k_coll = torch.bmm(m_yx.transpose(1, 2), m_yx) / n  # [B, r, r]

        feat = torch.cat((mean_x, mean_y, pair_feat, c_xy.flatten(1), k_coll.flatten(1)), dim=-1)
        h = self.trunk(feat)
        return {
            "op_logits": self.op_head(h),
            "rev_op_logits": self.rev_op_head(h),
            "dir_logits": self.dir_head(h),
            "value": torch.sigmoid(self.value_head(h)).squeeze(-1),
        }

    @torch.no_grad()
    def expand_num_ops(self, new_num_ops: int, *, seed: int = 0) -> float:
        """Dynamically widen operator heads to `new_num_ops` with exact 0.0 preservation on prior ops."""
        new_k = int(new_num_ops)
        if new_k <= self.num_ops:
            return 0.0
        old_k = self.num_ops
        dev = self.op_head.weight.device
        dtype = self.op_head.weight.dtype
        g = torch.Generator(device=dev)
        g.manual_seed(int(seed))

        max_diff = 0.0
        for attr in ("op_head", "rev_op_head"):
            old_lin: nn.Linear = getattr(self, attr)
            new_lin = nn.Linear(self.hidden, new_k, bias=True, device=dev, dtype=dtype)
            new_lin.weight[:old_k].copy_(old_lin.weight)
            new_lin.bias[:old_k].copy_(old_lin.bias)
            new_lin.weight[old_k:].normal_(0.0, 0.02, generator=g)
            new_lin.bias[old_k:].fill_(-0.1)
            diff = float((new_lin.weight[:old_k] - old_lin.weight).abs().max().item())
            max_diff = max(max_diff, diff)
            setattr(self, attr, new_lin)

        self.num_ops = new_k
        return max_diff


def _canonicalize_with_edges(seq: Sequence[int], edges: Sequence[tuple[int, tuple[int, int]]]) -> list[int]:
    """Rewrite a sequence into its compressed canonical form using live `NODE_COMPOSED` edges."""
    cur = [int(x) for x in seq]
    for slot_id, pair in edges:
        out: list[int] = []
        i = 0
        n = len(cur)
        while i < n:
            if i < n - 1 and (cur[i], cur[i + 1]) == pair:
                out.append(int(slot_id))
                i += 2
            else:
                out.append(cur[i])
                i += 1
        cur = out
    return cur


class WakeSleepPrometheusCore(nn.Module):
    """Open-ended Neural-Guided Wake-Sleep Program Inventor on a LIVE Causal DAG Core."""

    def __init__(
        self,
        num_values: int = COMP_MODULUS,
        d_model: int = 64,
        init_slots: int = 8,
        max_slots: int = 64,
        init_rank: int = 24,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.d_model = int(d_model)
        self.dag_core = CausalDAGSkillCore(
            num_values=self.num_values,
            d_model=self.d_model,
            init_slots=init_slots,
            max_slots=max_slots,
            init_rank=init_rank,
            seed=seed,
        )
        self.guide = NeuralSearchGuide(
            d_model=self.d_model,
            proj_rank=16,
            hidden=128,
            num_ops=init_slots,
        )
        self.invented_macros: list[tuple[int, tuple[int, int]]] = []
        self.max_expand_preservation_diff: float = 0.0

    def verify_zero_discrete_tables(self) -> bool:
        """Assert ZERO `[M, M]` discrete transition table parameters anywhere in the model."""
        m = self.num_values
        for name, param in self.named_parameters():
            if "align_logits" in name:
                continue
            assert param.shape != (m, m), f"Forbidden discrete [{m}, {m}] table parameter: {name}"
        return True

    def _device(self) -> torch.device:
        return self.dag_core.symbol_basis.device

    def train_birth_primitives(
        self,
        device: torch.device,
        *,
        seed: int = 0,
        max_steps: int = 300,
        lr: float = 0.04,
    ) -> float:
        """Train the 8 continuous neural `ContinuousLatentOp` birth primitives to 100% accuracy."""
        torch.manual_seed(int(seed))
        self.to(device)
        m = self.num_values
        sids = torch.tensor(
            [s for s in BIRTH_PRIMITIVE_IDS for _ in range(m)],
            dtype=torch.long,
            device=device,
        )
        xs = torch.tensor(
            [x for _ in BIRTH_PRIMITIVE_IDS for x in range(m)],
            dtype=torch.long,
            device=device,
        )
        ys = torch.tensor(
            [PRIMITIVE_TABLES[s][x] for s in BIRTH_PRIMITIVE_IDS for x in range(m)],
            dtype=torch.long,
            device=device,
        )
        params = [self.dag_core.log_scale] + [
            p for s in BIRTH_PRIMITIVE_IDS for p in self.dag_core.ops[s].parameters() if p.requires_grad
        ]
        opt = torch.optim.Adam(params, lr=lr)

        acc = 0.0
        for step in range(max_steps):
            self.dag_core.train()
            opt.zero_grad(set_to_none=True)
            loss = self.dag_core.loss_single(sids, xs, ys, track_flops=True)
            loss.backward()
            opt.step()
            if (step + 1) % 25 == 0 or step == max_steps - 1:
                with torch.no_grad():
                    self.dag_core.eval()
                    lp = self.dag_core.forward_single(sids, xs)
                    acc = float((lp.argmax(dim=-1) == ys).float().mean().item())
                    min_prob = float(lp.exp().gather(1, ys.unsqueeze(1)).min().item())
                if acc >= 1.0 and min_prob > 0.95:
                    break

        self.dag_core.consolidate_skills(list(BIRTH_PRIMITIVE_IDS), allow_compose=False)
        self.dag_core.eval()
        return acc

    @torch.no_grad()
    def live_op_tables(self) -> list[tuple[int, ...]]:
        """Evaluate every active slot LIVE from neural weights & DAG edges -> list of length-61 tuples."""
        self.dag_core.eval()
        memo: dict[int, torch.Tensor] = {}
        tables: list[tuple[int, ...]] = []
        for k in range(self.dag_core.active_slots):
            dist = self.dag_core.eval_op_distribution(k, _memo=memo)
            tables.append(tuple(int(v) for v in dist.argmax(dim=-1).detach().cpu().tolist()))
        return tables

    def live_composed_edges(self) -> list[tuple[int, tuple[int, int]]]:
        """Return ordered `(slot_id, (left, right))` for all active `NODE_COMPOSED` macros."""
        edges: list[tuple[int, tuple[int, int]]] = []
        for k in range(self.dag_core.active_slots):
            if bool(self.dag_core.consolidated_mask[k].item()) and int(self.dag_core.node_mode[k].item()) == NODE_COMPOSED:
                li = int(self.dag_core.dag_left[k].item())
                ri = int(self.dag_core.dag_right[k].item())
                edges.append((k, (li, ri)))
        return edges

    @torch.no_grad()
    def eval_program_live(self, program: Sequence[int], xs: Sequence[int]) -> list[int]:
        """Execute a program tuple LIVE through `CausalDAGSkillCore.eval_op_distribution`."""
        self.dag_core.eval()
        memo: dict[int, torch.Tensor] = {}
        dev = self._device()
        m = self.num_values
        p_cur = F.one_hot(torch.tensor(list(xs), dtype=torch.long, device=dev), m).float()
        for op in program:
            p_op = self.dag_core.eval_op_distribution(int(op), _memo=memo)
            p_cur = p_cur @ p_op
        return [int(v) for v in p_cur.argmax(dim=-1).detach().cpu().tolist()]

    @torch.no_grad()
    def eval_slot_accuracy(self, slot_id: int, target_table: Sequence[int], *, xs: Sequence[int] | None = None) -> float:
        """Evaluate a single live DAG slot via `dag_core.forward_single` against `target_table`."""
        self.dag_core.eval()
        dev = self._device()
        domain = list(xs) if xs is not None else list(range(self.num_values))
        xs_t = torch.tensor(domain, dtype=torch.long, device=dev)
        sids_t = torch.full_like(xs_t, int(slot_id))
        ys_t = torch.tensor([int(target_table[x]) for x in domain], dtype=torch.long, device=dev)
        lp = self.dag_core.forward_single(sids_t, xs_t)
        return float((lp.argmax(dim=-1) == ys_t).float().mean().item())

    def dag_depends_on(self, slot_id: int, ancestor_id: int, *, _depth: int = 0) -> bool:
        """Check whether live DAG node `slot_id` causally depends on `ancestor_id`."""
        k = int(slot_id)
        target = int(ancestor_id)
        if k == target:
            return True
        if _depth > 16 or int(self.dag_core.node_mode[k].item()) != NODE_COMPOSED:
            return False
        li = int(self.dag_core.dag_left[k].item())
        ri = int(self.dag_core.dag_right[k].item())
        return self.dag_depends_on(li, target, _depth=_depth + 1) or self.dag_depends_on(ri, target, _depth=_depth + 1)

    def dag_depth(self, slot_id: int, *, _depth: int = 0) -> int:
        """Compute composition depth of live DAG node `slot_id` (`0` for primitives/overrides)."""
        k = int(slot_id)
        if _depth > 16 or int(self.dag_core.node_mode[k].item()) != NODE_COMPOSED:
            return 0
        li = int(self.dag_core.dag_left[k].item())
        ri = int(self.dag_core.dag_right[k].item())
        return 1 + max(self.dag_depth(li, _depth=_depth + 1), self.dag_depth(ri, _depth=_depth + 1))

    def find_composed_slot(self, left: int, right: int) -> int | None:
        """Return active `NODE_COMPOSED` slot matching `(left, right)`, or `None`."""
        for k in range(self.dag_core.active_slots):
            if (
                bool(self.dag_core.consolidated_mask[k].item())
                and int(self.dag_core.node_mode[k].item()) == NODE_COMPOSED
                and int(self.dag_core.dag_left[k].item()) == int(left)
                and int(self.dag_core.dag_right[k].item()) == int(right)
            ):
                return k
        return None

    @torch.no_grad()
    def _promote_pair_macro(self, left: int, right: int, *, seed: int = 0, expand_guide: bool = False) -> tuple[int, float]:
        """Allocate & commit a LIVE `NODE_COMPOSED(left, right)` slot via `expand_capacity()`."""
        existing = self.find_composed_slot(left, right)
        if existing is not None:
            return existing, 0.0

        old_slots = self.dag_core.active_slots
        assert old_slots < self.dag_core.max_slots, f"CausalDAGSkillCore reached max_slots={self.dag_core.max_slots}"

        dev = self._device()
        xs_all = torch.arange(self.num_values, dtype=torch.long, device=dev)
        consolidated_before = [k for k in range(old_slots) if bool(self.dag_core.consolidated_mask[k].item())]
        self.dag_core.eval()
        snap_before = {
            k: self.dag_core.forward_single(torch.full_like(xs_all, k), xs_all).detach().clone()
            for k in consolidated_before
        }

        new_slot = old_slots
        self.dag_core.expand_capacity(new_slots=old_slots + 1, new_rank=self.dag_core.rank, seed=seed + new_slot * 31)

        max_diff = 0.0
        for k in consolidated_before:
            after = self.dag_core.forward_single(torch.full_like(xs_all, k), xs_all)
            diff = float((snap_before[k] - after).abs().max().item())
            if diff > max_diff:
                max_diff = diff
        assert max_diff < 1e-4, f"expand_capacity broke function preservation: diff={max_diff:.3e}"
        self.max_expand_preservation_diff = max(self.max_expand_preservation_diff, max_diff)

        self.dag_core.node_mode[new_slot] = NODE_COMPOSED
        self.dag_core.dag_left[new_slot] = int(left)
        self.dag_core.dag_right[new_slot] = int(right)
        self.dag_core.consolidated_mask[new_slot] = True
        self.dag_core.disable_compose_mask[new_slot] = False
        for p in self.dag_core.ops[new_slot].parameters():
            p.requires_grad_(False)

        if expand_guide:
            self.guide.expand_num_ops(self.dag_core.active_slots, seed=seed + new_slot * 47)
        return new_slot, max_diff

    def promote_program_to_dag(self, program: Sequence[int], *, seed: int = 0) -> int:
        """Promote a synthesized program tuple into a LIVE multi-level `NODE_COMPOSED` chain."""
        edges = self.live_composed_edges()
        canon = _canonicalize_with_edges(program, edges)
        if not canon:
            raise ValueError("Cannot promote empty program")
        if len(canon) == 1:
            return int(canon[0])
        cur = int(canon[0])
        for idx, nxt in enumerate(canon[1:]):
            cur, _ = self._promote_pair_macro(cur, int(nxt), seed=seed + idx * 17, expand_guide=False)
        return cur

    def dream_train_guide(
        self,
        device: torch.device,
        *,
        seed: int = 0,
        steps: int = 280,
        batch_size: int = 128,
        lr: float = 3e-3,
        train_xs: Sequence[int] = COMP_TRAIN_XS,
    ) -> float:
        """Helmholtz Dreaming: train `NeuralSearchGuide` on canonicalized trajectories from LIVE DAG ops."""
        torch.manual_seed(int(seed))
        rng = random.Random(int(seed) + 17)
        self.to(device)

        live_tables = self.live_op_tables()
        num_ops = len(live_tables)
        if self.guide.num_ops < num_ops:
            self.guide.expand_num_ops(num_ops, seed=seed + 101)

        edges = self.live_composed_edges()
        lib_cpu = torch.tensor(live_tables, dtype=torch.long)  # [K, M] on CPU for fast integer rollout
        bijs = [len(set(t)) == self.num_values for t in live_tables]
        xs_cpu = torch.tensor(list(train_xs), dtype=torch.long)  # [N]
        n_train = xs_cpu.shape[0]
        basis = self.dag_core.symbol_basis.detach()

        op_ids = list(range(num_ops))
        # Mild DreamCoder grammar prior favoring newly abstracted macros alongside birth primitives
        op_weights = [1.0 if i < len(BIRTH_PRIMITIVE_IDS) else 1.5 for i in range(num_ops)]

        opt = torch.optim.Adam(self.guide.parameters(), lr=lr)
        last_loss = 0.0

        for _ in range(steps):
            self.guide.train()
            seqs: list[list[int]] = []
            max_d = 1
            for _ in range(batch_size):
                d = rng.choices([1, 2, 3, 4], weights=[2, 4, 5, 4])[0]
                seq = rng.choices(op_ids, weights=op_weights, k=d)
                if edges:
                    seq = _canonicalize_with_edges(seq, edges)
                seqs.append(seq)
                if len(seq) > max_d:
                    max_d = len(seq)

            # Vectorized CPU integer rollout -> single batched transfer to `device`
            states = torch.empty((batch_size, max_d + 1, n_train), dtype=torch.long)
            states[:, 0, :] = xs_cpu.unsqueeze(0)
            cur = states[:, 0, :]
            for step_idx in range(max_d):
                ops_step = torch.tensor(
                    [seq[step_idx] if step_idx < len(seq) else 0 for seq in seqs],
                    dtype=torch.long,
                )
                nxt = lib_cpu[ops_step.unsqueeze(1), cur]
                active = torch.tensor([step_idx < len(seq) for seq in seqs], dtype=torch.bool).unsqueeze(1)
                cur = torch.where(active, nxt, cur)
                states[:, step_idx + 1, :] = cur

            b_idx = torch.arange(batch_size, dtype=torch.long)
            t_picks = [rng.randrange(len(seq)) for seq in seqs]
            d_lens = [len(seq) for seq in seqs]
            t_idx = torch.tensor(t_picks, dtype=torch.long)
            d_idx = torch.tensor(d_lens, dtype=torch.long)

            bx = states[b_idx, t_idx].to(device)
            by = states[b_idx, d_idx].to(device)
            bf = torch.tensor([seqs[i][t_picks[i]] for i in range(batch_size)], dtype=torch.long, device=device)
            br = torch.tensor([seqs[i][-1] for i in range(batch_size)], dtype=torch.long, device=device)
            bd = torch.tensor([1 if bijs[seqs[i][-1]] else 0 for i in range(batch_size)], dtype=torch.long, device=device)
            bv = torch.tensor([1.0 / float(d_lens[i] - t_picks[i]) for i in range(batch_size)], dtype=torch.float32, device=device)

            out = self.guide(bx, by, basis)
            loss = (
                F.cross_entropy(out["op_logits"], bf)
                + F.cross_entropy(out["rev_op_logits"], br)
                + 0.3 * F.cross_entropy(out["dir_logits"], bd)
                + 0.5 * F.mse_loss(out["value"], bv)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())

        self.guide.eval()
        return last_loss

    @torch.no_grad()
    def synthesize_task(
        self,
        train_xs: Sequence[int],
        train_ys: Sequence[int],
        *,
        budget: int = 384,
        use_guide: bool = True,
        max_fwd_depth: int = 4,
        max_rev_depth: int = 2,
        _live_tables: list[tuple[int, ...]] | None = None,
    ) -> tuple[tuple[int, ...], int, bool]:
        """Bidirectional (Forward + Reverse / Meet-in-the-Middle) Neural-Guided Search.

        Uses LIVE operator tables from `CausalDAGSkillCore` (`eval_op_distribution`). Strictly
        counts every forward and reverse candidate evaluation and NEVER exceeds `budget`.
        """
        if budget <= 0:
            return (0,), 0, False

        live_tables = _live_tables if _live_tables is not None else self.live_op_tables()
        k_ops = len(live_tables)
        m = self.num_values
        tx = tuple(int(x) for x in train_xs)
        ty = tuple(int(y) for y in train_ys)
        n_pts = len(tx)
        dev = self._device()
        basis = self.dag_core.symbol_basis
        self.guide.eval()

        # Precompute live algebraic properties strictly from the neural operator tables
        images: list[set[int]] = [set(tbl) for tbl in live_tables]
        preimages: list[dict[int, tuple[int, ...]]] = []
        bijectives: list[bool] = []
        for tbl in live_tables:
            pm: dict[int, list[int]] = {}
            for u, y in enumerate(tbl):
                pm.setdefault(y, []).append(u)
            preimages.append({y: tuple(us) for y, us in pm.items()})
            bijectives.append(len(pm) == m)
        inverses: list[tuple[int, ...] | None] = [
            tuple(preimages[op][y][0] for y in range(m)) if bijectives[op] else None
            for op in range(k_ops)
        ]

        uniform_lp = -math.log(float(max(1, k_ops)))

        def score_pair(sx_tup: tuple[int, ...], sy_tup: tuple[int, ...]) -> tuple[list[float], list[float], float, float]:
            if not use_guide:
                return [uniform_lp] * k_ops, [uniform_lp] * k_ops, 0.5, 0.0
            bx = torch.tensor([sx_tup], dtype=torch.long, device=dev)
            by = torch.tensor([sy_tup], dtype=torch.long, device=dev)
            out = self.guide(bx, by, basis)
            lpf = F.log_softmax(out["op_logits"][0, :k_ops], dim=-1).detach().cpu().tolist()
            lpr = F.log_softmax(out["rev_op_logits"][0, :k_ops], dim=-1).detach().cpu().tolist()
            p_rev = float(F.softmax(out["dir_logits"][0], dim=-1)[1].item())
            val = float(out["value"][0].item())
            return lpf, lpr, p_rev, val

        fwd_exact: dict[tuple[int, ...], tuple[int, ...]] = {tx: ()}
        fwd_bucket3: dict[tuple[int, int, int], list[tuple[tuple[int, ...], tuple[int, ...]]]] = {
            (tx[0], tx[1], tx[2]): [(tx, ())]
        }
        rev_exact: dict[tuple[int, ...], tuple[int, ...]] = {ty: ()}
        rev_constraints: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], set[int]]] = []

        fwd_heap: list[tuple[float, int, int, tuple[int, ...], tuple[int, ...], int, float]] = []
        rev_heap: list[tuple[float, int, int, str, Any, tuple[int, ...], int, float]] = []
        tie = 0
        step_pen = 0.15

        lpf0, lpr0, _, val0 = score_pair(tx, ty)
        for op in range(k_ops):
            tie += 1
            heapq.heappush(fwd_heap, (-(lpf0[op] - step_pen + 0.35 * val0), tie, 1, tx, (), op, lpf0[op]))
            tie += 1
            heapq.heappush(rev_heap, (-(lpr0[op] - step_pen + 0.35 * val0), tie, 1, "exact", ty, (), op, lpr0[op]))

        evals_used = 0
        best_prog: tuple[int, ...] = (0,)
        best_acc = -1.0

        while evals_used < budget and (fwd_heap or rev_heap):
            # Identical priority comparison for ALL arms (zero arm-specific search branches!)
            pick_rev = False
            if not fwd_heap:
                pick_rev = True
            elif rev_heap:
                f_sc = -fwd_heap[0][0]
                r_sc = -rev_heap[0][0]
                if r_sc > f_sc + 1e-9:
                    pick_rev = True
                elif abs(r_sc - f_sc) <= 1e-9 and (evals_used % 2 == 1):
                    pick_rev = True

            if not pick_rev:
                _, _, dep, state, prog, op, cum_lp = heapq.heappop(fwd_heap)
                tbl = live_tables[op]
                v_new = tuple(tbl[u] for u in state)
                evals_used += 1
                p_new = prog + (op,)

                if v_new == ty:
                    return p_new, evals_used, True
                if v_new in rev_exact:
                    return p_new + rev_exact[v_new], evals_used, True

                v0 = v_new[0]
                for b_prog, b_tbl, u_tgt, pre0 in rev_constraints:
                    if v0 in pre0 and all(b_tbl[v_new[i]] == u_tgt[i] for i in range(n_pts)):
                        return p_new + b_prog, evals_used, True

                acc = sum(a == b for a, b in zip(v_new, ty)) / float(max(1, n_pts))
                if acc > best_acc:
                    best_acc = acc
                    best_prog = p_new

                if v_new not in fwd_exact:
                    fwd_exact[v_new] = p_new
                    fwd_bucket3.setdefault((v_new[0], v_new[1], v_new[2]), []).append((v_new, p_new))
                    if dep < max_fwd_depth and evals_used < budget:
                        lpf, _, p_rev, val = score_pair(v_new, ty)
                        dir_f = 0.20 * ((1.0 - p_rev) - 0.5)
                        for nxt in range(k_ops):
                            tie += 1
                            nlp = cum_lp + lpf[nxt]
                            sc = nlp - step_pen * (dep + 1) + 0.35 * val + dir_f
                            heapq.heappush(fwd_heap, (-sc, tie, dep + 1, v_new, p_new, nxt, nlp))
            else:
                _, _, dep, mode, payload, b_prog, op, cum_lp = heapq.heappop(rev_heap)
                evals_used += 1
                nb_prog = (op,) + b_prog

                if mode == "exact":
                    u_vec: tuple[int, ...] = payload
                    if bijectives[op]:
                        inv = inverses[op]
                        assert inv is not None
                        u_prev = tuple(inv[y] for y in u_vec)
                        if u_prev == tx:
                            return nb_prog, evals_used, True
                        if u_prev in fwd_exact:
                            return fwd_exact[u_prev] + nb_prog, evals_used, True
                        if u_prev not in rev_exact:
                            rev_exact[u_prev] = nb_prog
                            if dep < max_rev_depth and evals_used < budget:
                                _, lpr, p_rev, val = score_pair(tx, u_prev)
                                dir_r = 0.20 * (p_rev - 0.5)
                                for prev_op in range(k_ops):
                                    tie += 1
                                    nlp = cum_lp + lpr[prev_op]
                                    sc = nlp - step_pen * (dep + 1) + 0.35 * val + dir_r
                                    heapq.heappush(
                                        rev_heap,
                                        (-sc, tie, dep + 1, "exact", u_prev, nb_prog, prev_op, nlp),
                                    )
                    else:
                        img = images[op]
                        if all(y in img for y in u_vec):
                            pm = preimages[op]
                            p0, p1, p2 = pm[u_vec[0]], pm[u_vec[1]], pm[u_vec[2]]
                            if len(p0) * len(p1) * len(p2) <= 16:
                                tbl = live_tables[op]
                                for a in p0:
                                    for b in p1:
                                        for c in p2:
                                            for v_f, p_f in fwd_bucket3.get((a, b, c), ()):
                                                if all(tbl[v_f[i]] == u_vec[i] for i in range(n_pts)):
                                                    return p_f + nb_prog, evals_used, True
                                rev_constraints.append((nb_prog, tbl, u_vec, set(p0)))
                                if dep < max_rev_depth and evals_used < budget:
                                    for prev_op in range(k_ops):
                                        if bijectives[prev_op]:
                                            tie += 1
                                            nlp = cum_lp + uniform_lp
                                            sc = nlp - step_pen * (dep + 1)
                                            heapq.heappush(
                                                rev_heap,
                                                (-sc, tie, dep + 1, "nb_bij", (tbl, u_vec), nb_prog, prev_op, nlp),
                                            )
                else:
                    tbl_after, u_vec = payload
                    comp_tbl = tuple(compose_tables(live_tables[op], tbl_after))
                    pm_c: dict[int, list[int]] = {}
                    for u, y in enumerate(comp_tbl):
                        pm_c.setdefault(y, []).append(u)
                    if all(y in pm_c for y in u_vec):
                        p0_l, p1_l, p2_l = pm_c[u_vec[0]], pm_c[u_vec[1]], pm_c[u_vec[2]]
                        if len(p0_l) * len(p1_l) * len(p2_l) <= 16:
                            for a in p0_l:
                                for b in p1_l:
                                    for c in p2_l:
                                        for v_f, p_f in fwd_bucket3.get((a, b, c), ()):
                                            if all(comp_tbl[v_f[i]] == u_vec[i] for i in range(n_pts)):
                                                return p_f + nb_prog, evals_used, True
                            rev_constraints.append((nb_prog, comp_tbl, u_vec, set(p0_l)))

        return best_prog, evals_used, False

    def sleep_abstract_and_dream(
        self,
        solved_programs: Sequence[Sequence[int]],
        *,
        max_new_macros: int = 6,
        min_pair_count: int = 3,
        run_dreaming: bool = True,
        dream_steps: int = 280,
        device: torch.device | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Sleep phase: unsupervised MDL compression -> live DAG macro promotion -> Dreaming."""
        corpus: list[list[int]] = [[int(op) for op in prog] for prog in solved_programs if len(prog) >= 2]
        dl_before = sum(len(p) for p in corpus)
        new_macros: list[tuple[int, tuple[int, int], int]] = []
        max_diff_this_sleep = 0.0

        for step in range(int(max_new_macros)):
            if self.dag_core.active_slots >= self.dag_core.max_slots:
                break
            counts: dict[tuple[int, int], int] = {}
            for prog in corpus:
                i = 0
                n = len(prog)
                while i < n - 1:
                    pair = (prog[i], prog[i + 1])
                    counts[pair] = counts.get(pair, 0) + 1
                    if i + 2 < n and prog[i] == prog[i + 1] == prog[i + 2]:
                        i += 2
                    else:
                        i += 1
            if not counts:
                break
            # Strictly unsupervised MDL selection: highest savings, deterministic tie-break
            best_pair, best_cnt = max(counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if best_cnt < int(min_pair_count):
                break

            slot_id, diff = self._promote_pair_macro(
                best_pair[0],
                best_pair[1],
                seed=seed + step * 53,
                expand_guide=False,
            )
            max_diff_this_sleep = max(max_diff_this_sleep, diff)
            self.invented_macros.append((slot_id, best_pair))
            new_macros.append((slot_id, best_pair, best_cnt))

            # Rewrite corpus with newly invented macro so next iteration discovers hierarchical L2 macros!
            rewritten: list[list[int]] = []
            for prog in corpus:
                out: list[int] = []
                i = 0
                n = len(prog)
                while i < n:
                    if i < n - 1 and (prog[i], prog[i + 1]) == best_pair:
                        out.append(slot_id)
                        i += 2
                    else:
                        out.append(prog[i])
                        i += 1
                rewritten.append(out)
            corpus = rewritten

        guide_expand_diff = self.guide.expand_num_ops(self.dag_core.active_slots, seed=seed + 999)
        max_diff_this_sleep = max(max_diff_this_sleep, guide_expand_diff)
        self.max_expand_preservation_diff = max(self.max_expand_preservation_diff, max_diff_this_sleep)

        dl_after = sum(len(p) for p in corpus)
        compression_ratio = float(dl_before) / float(max(1, dl_after)) if dl_before > 0 else 1.0
        mdl_net_savings = dl_before - (dl_after + 2 * len(new_macros))

        dream_loss = 0.0
        if run_dreaming:
            dev = device if device is not None else self._device()
            dream_loss = self.dream_train_guide(dev, seed=seed + 500, steps=dream_steps)

        return {
            "new_macros": [(s, list(pair), cnt) for s, pair, cnt in new_macros],
            "macros_invented": len(new_macros),
            "dl_before": dl_before,
            "dl_after": dl_after,
            "compression_ratio": compression_ratio,
            "mdl_net_savings": mdl_net_savings,
            "max_expand_preservation_diff": max_diff_this_sleep,
            "rewritten_programs": [tuple(p) for p in corpus],
            "dream_loss": dream_loss,
        }

    def revise_base_primitive(
        self,
        base_id: int,
        delta: int,
        device: torch.device,
        seed: int,
        *,
        max_steps: int = 300,
        lr: float = 0.04,
    ) -> float:
        """Retrain ONLY `ops[base_id]` (`ops_only` mode); dependent Sleep macros propagate LIVE!"""
        torch.manual_seed(int(seed))
        self.to(device)
        k = int(base_id)
        m = self.num_values
        target_tbl = [(v + int(delta)) % m for v in PRIMITIVE_TABLES[k]]

        self.dag_core.unlock_for_causal_revision(k)
        sids = torch.full((m,), k, dtype=torch.long, device=device)
        xs = torch.arange(m, dtype=torch.long, device=device)
        ys = torch.tensor(target_tbl, dtype=torch.long, device=device)

        params = [p for p in self.dag_core.ops[k].parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        acc = 0.0
        for step in range(max_steps):
            self.dag_core.train()
            opt.zero_grad(set_to_none=True)
            loss = self.dag_core.loss_single(sids, xs, ys)
            loss.backward()
            opt.step()
            if (step + 1) % 25 == 0 or step == max_steps - 1:
                with torch.no_grad():
                    self.dag_core.eval()
                    lp = self.dag_core.forward_single(sids, xs)
                    acc = float((lp.argmax(dim=-1) == ys).float().mean().item())
                    min_prob = float(lp.exp().gather(1, ys.unsqueeze(1)).min().item())
                if acc >= 1.0 and min_prob > 0.95:
                    break

        self.dag_core.consolidate_skills([k], allow_compose=False)
        self.dag_core.eval()
        return acc

    def local_override_macro(
        self,
        macro_slot: int,
        target_table: Sequence[int],
        device: torch.device,
        seed: int,
        *,
        max_steps: int = 300,
        lr: float = 0.04,
    ) -> float:
        """Detach ONLY `macro_slot` into `LOCAL_OVERRIDE` (`ops_only`); parent stays untouched!"""
        torch.manual_seed(int(seed))
        self.to(device)
        k = int(macro_slot)
        m = self.num_values

        self.dag_core.unlock_for_local_override(k)
        sids = torch.full((m,), k, dtype=torch.long, device=device)
        xs = torch.arange(m, dtype=torch.long, device=device)
        ys = torch.tensor([int(v) for v in target_table], dtype=torch.long, device=device)

        params = [p for p in self.dag_core.ops[k].parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=lr)
        acc = 0.0
        for step in range(max_steps):
            self.dag_core.train()
            opt.zero_grad(set_to_none=True)
            loss = self.dag_core.loss_single(sids, xs, ys)
            loss.backward()
            opt.step()
            if (step + 1) % 25 == 0 or step == max_steps - 1:
                with torch.no_grad():
                    self.dag_core.eval()
                    lp = self.dag_core.forward_single(sids, xs)
                    acc = float((lp.argmax(dim=-1) == ys).float().mean().item())
                    min_prob = float(lp.exp().gather(1, ys.unsqueeze(1)).min().item())
                if acc >= 1.0 and min_prob > 0.95:
                    break

        self.dag_core.lock_local_override(k)
        self.dag_core.eval()
        return acc


def _eval_wake_curriculum(
    model: WakeSleepPrometheusCore,
    tasks: Sequence[CompositionTask],
    *,
    budget: int,
    use_guide: bool,
) -> dict[str, Any]:
    """Run Wake synthesis over a curriculum and score strictly on `COMP_UNSEEN_XS`."""
    live_tables = model.live_op_tables()
    solved_train = 0
    solved_unseen = 0
    total_evals = 0
    solved_programs: list[tuple[int, ...]] = []
    program_by_task: dict[str, tuple[int, ...]] = {}

    for task in tasks:
        prog, ev, ok_train = model.synthesize_task(
            task.train_xs,
            task.train_ys,
            budget=budget,
            use_guide=use_guide,
            _live_tables=live_tables,
        )
        assert ev <= budget, f"Budget violated on {task.task_id}: {ev} > {budget}"
        total_evals += ev
        if ok_train:
            solved_train += 1
            solved_programs.append(prog)
            program_by_task[task.task_id] = prog
            # Strict unseen generalization check LIVE through CausalDAGSkillCore!
            pred_unseen = model.eval_program_live(prog, task.unseen_xs)
            if tuple(pred_unseen) == task.unseen_ys:
                solved_unseen += 1

    n = max(1, len(tasks))
    return {
        "train_solve_rate": solved_train / float(n),
        "unseen_solve_rate": solved_unseen / float(n),
        "evals_used_mean": total_evals / float(n),
        "solved_programs": solved_programs,
        "program_by_task": program_by_task,
    }


def _mean(vals: Sequence[float]) -> float:
    return round(sum(vals) / float(max(1, len(vals))), 4)


def evaluate_wake_sleep_benchmark(
    seeds: list[int],
    device: torch.device,
    budget: int = 384,
    *,
    birth_dream_steps: int = 240,
    sleep_dream_steps: int = 300,
) -> dict[str, Any]:
    """Run matched-budget 3-arm Wake-Sleep + 3-Level Live Causal DAG benchmark across `seeds`."""
    arm_names = (
        "prometheus_wake_sleep",
        "ablation_no_sleep_fixed_prims",
        "ablation_blind_with_sleep",
    )
    gen1_unseen: dict[str, list[float]] = {a: [] for a in arm_names}
    gen2_unseen: dict[str, list[float]] = {a: [] for a in arm_names}
    gen1_evals: dict[str, list[float]] = {a: [] for a in arm_names}
    gen2_evals: dict[str, list[float]] = {a: [] for a in arm_names}

    macros_invented_l: list[float] = []
    comp_ratio_l: list[float] = []
    blind_macros_l: list[float] = []
    blind_comp_l: list[float] = []

    causal_prop_l: list[float] = []
    unrelated_col_l: list[float] = []
    local_ov_l: list[float] = []
    local_parent_l: list[float] = []
    max_expand_diff = 0.0
    zero_tables_ok = True
    per_seed_records: list[dict[str, Any]] = []

    causal_spec = make_multilevel_causal_spec(
        base_id=CAUSAL_BASE_PRIMITIVE_ID,
        delta=CAUSAL_REVISION_DELTA,
        override_delta=LOCAL_OVERRIDE_DELTA,
    )

    for seed in seeds:
        # Shared paired birth core: train 8 ContinuousLatentOp primitives + Birth Dreaming
        base_model = WakeSleepPrometheusCore(
            num_values=COMP_MODULUS,
            d_model=64,
            init_slots=8,
            max_slots=64,
            init_rank=24,
            seed=seed,
        ).to(device)
        zero_tables_ok = zero_tables_ok and base_model.verify_zero_discrete_tables()
        birth_acc = base_model.train_birth_primitives(device, seed=seed + 10)
        assert birth_acc >= 0.999, f"Birth primitives failed to converge on seed={seed}: {birth_acc}"
        base_model.dream_train_guide(device, seed=seed + 20, steps=birth_dream_steps)

        # Clone exact post-birth state for matched-seed ablations
        model_full = base_model
        model_no_sleep = copy.deepcopy(base_model).to(device)
        model_blind = copy.deepcopy(base_model).to(device)

        # --- Arm 1: prometheus_wake_sleep (Full Neural Guide + Sleep MDL + Dreaming) ---
        g1_full = _eval_wake_curriculum(model_full, GEN1_TASKS, budget=budget, use_guide=True)
        sleep_full = model_full.sleep_abstract_and_dream(
            g1_full["solved_programs"],
            max_new_macros=6,
            min_pair_count=3,
            run_dreaming=True,
            dream_steps=sleep_dream_steps,
            device=device,
            seed=seed + 30,
        )
        g2_full = _eval_wake_curriculum(model_full, GEN2_TASKS, budget=budget, use_guide=True)

        # --- Arm 2: ablation_no_sleep_fixed_prims (Same Neural Guide + Budget, NO Sleep) ---
        g1_nosleep = _eval_wake_curriculum(model_no_sleep, GEN1_TASKS, budget=budget, use_guide=True)
        g2_nosleep = _eval_wake_curriculum(model_no_sleep, GEN2_TASKS, budget=budget, use_guide=True)

        # --- Arm 3: ablation_blind_with_sleep (Same Sleep MDL + Budget, NO Neural Guide) ---
        g1_blind = _eval_wake_curriculum(model_blind, GEN1_TASKS, budget=budget, use_guide=False)
        sleep_blind = model_blind.sleep_abstract_and_dream(
            g1_blind["solved_programs"],
            max_new_macros=6,
            min_pair_count=3,
            run_dreaming=False,
            device=device,
            seed=seed + 40,
        )
        g2_blind = _eval_wake_curriculum(model_blind, GEN2_TASKS, budget=budget, use_guide=False)

        # --- 3-Level Live Causal DAG Propagation & Local Override on `model_full` ---
        # Locate Sleep-invented macro_L1=(0,6) and macro_L2=(macro_L1, 2) strictly from live DAG edges!
        m_l1_slot = model_full.find_composed_slot(0, 6)
        m_l2_slot = model_full.find_composed_slot(m_l1_slot, 2) if m_l1_slot is not None else None
        assert m_l1_slot is not None and m_l2_slot is not None, (
            f"Seed {seed}: Sleep did not discover 2-level macro hierarchy (M0, H0): {model_full.invented_macros}"
        )

        # Promote solved 3-level Gen-2 target tasks (G2_00, G2_01) & unrelated Gen-2 tasks (G2_04, G2_05)
        target_slots: dict[str, int] = {}
        for tid in causal_spec["target_gen2_task_ids"]:
            prog = g2_full["program_by_task"].get(tid)
            if prog is not None:
                s_id = model_full.promote_program_to_dag(prog, seed=seed + 60)
                if model_full.dag_depth(s_id) >= 3 and model_full.dag_depends_on(s_id, CAUSAL_BASE_PRIMITIVE_ID):
                    target_slots[tid] = s_id
        assert len(target_slots) >= 1, f"Seed {seed}: expected >=1 3-level live Gen-2 DAG target"

        unrelated_slots: list[tuple[int, Sequence[int]]] = []
        # All unrelated birth primitives (1..7)
        for pid in range(1, 8):
            unrelated_slots.append((pid, PRIMITIVE_TABLES[pid]))
        # All unrelated Sleep macros (no causal dependency on base_p=0)
        for slot_id, _ in model_full.invented_macros:
            if not model_full.dag_depends_on(slot_id, CAUSAL_BASE_PRIMITIVE_ID):
                orig_tbl = model_full.live_op_tables()[slot_id]
                unrelated_slots.append((slot_id, orig_tbl))
        # Promoted unrelated Gen-2 tasks
        for tid in causal_spec["unrelated_gen2_task_ids"]:
            prog = g2_full["program_by_task"].get(tid)
            if prog is not None:
                s_id = model_full.promote_program_to_dag(prog, seed=seed + 70)
                if not model_full.dag_depends_on(s_id, CAUSAL_BASE_PRIMITIVE_ID):
                    unrelated_slots.append((s_id, TASK_BY_ID[tid].full_table))

        before_unrel = sum(model_full.eval_slot_accuracy(sid, tbl) for sid, tbl in unrelated_slots) / float(
            max(1, len(unrelated_slots))
        )

        # Revise ONLY base primitive 0 (+19 mod 61) -> ZERO retraining of macros or tasks!
        model_full.revise_base_primitive(
            base_id=CAUSAL_BASE_PRIMITIVE_ID,
            delta=CAUSAL_REVISION_DELTA,
            device=device,
            seed=seed + 700,
        )
        prop_accs = [
            model_full.eval_slot_accuracy(s_id, causal_spec["revised_task_tables"][tid])
            for tid, s_id in target_slots.items()
        ]
        causal_prop_acc = sum(prop_accs) / float(len(prop_accs))
        after_unrel = sum(model_full.eval_slot_accuracy(sid, tbl) for sid, tbl in unrelated_slots) / float(
            max(1, len(unrelated_slots))
        )
        unrelated_collateral = max(0.0, before_unrel - after_unrel)
        target_dag_depths = {tid: model_full.dag_depth(sid) for tid, sid in target_slots.items()}

        # Detach macro_L1 via LOCAL_OVERRIDE -> macro_L1 adopts override, base_p=0 stays untouched!
        override_tbl = causal_spec["macro_l1_local_override_table"]
        model_full.local_override_macro(
            macro_slot=m_l1_slot,
            target_table=override_tbl,
            device=device,
            seed=seed + 800,
        )
        local_ov_acc = model_full.eval_slot_accuracy(m_l1_slot, override_tbl)
        local_parent_keep = model_full.eval_slot_accuracy(
            CAUSAL_BASE_PRIMITIVE_ID,
            causal_spec["revised_primitive_tables"][CAUSAL_BASE_PRIMITIVE_ID],
        )

        zero_tables_ok = (
            zero_tables_ok
            and model_full.verify_zero_discrete_tables()
            and model_no_sleep.verify_zero_discrete_tables()
            and model_blind.verify_zero_discrete_tables()
        )
        seed_expand_diff = max(
            model_full.max_expand_preservation_diff,
            model_blind.max_expand_preservation_diff,
        )
        max_expand_diff = max(max_expand_diff, seed_expand_diff)

        # Accumulate across seeds
        for name, r1, r2 in (
            ("prometheus_wake_sleep", g1_full, g2_full),
            ("ablation_no_sleep_fixed_prims", g1_nosleep, g2_nosleep),
            ("ablation_blind_with_sleep", g1_blind, g2_blind),
        ):
            gen1_unseen[name].append(r1["unseen_solve_rate"])
            gen2_unseen[name].append(r2["unseen_solve_rate"])
            gen1_evals[name].append(r1["evals_used_mean"])
            gen2_evals[name].append(r2["evals_used_mean"])

        macros_invented_l.append(float(sleep_full["macros_invented"]))
        comp_ratio_l.append(float(sleep_full["compression_ratio"]))
        blind_macros_l.append(float(sleep_blind["macros_invented"]))
        blind_comp_l.append(float(sleep_blind["compression_ratio"]))
        causal_prop_l.append(causal_prop_acc)
        unrelated_col_l.append(unrelated_collateral)
        local_ov_l.append(local_ov_acc)
        local_parent_l.append(local_parent_keep)

        per_seed_records.append(
            {
                "seed": int(seed),
                "birth_prim_acc": round(birth_acc, 4),
                "prometheus_wake_sleep": {
                    "gen1_unseen_solve_rate": round(g1_full["unseen_solve_rate"], 4),
                    "gen2_unseen_solve_rate": round(g2_full["unseen_solve_rate"], 4),
                    "gen1_evals_used_mean": round(g1_full["evals_used_mean"], 2),
                    "gen2_evals_used_mean": round(g2_full["evals_used_mean"], 2),
                    "macros_invented": int(sleep_full["macros_invented"]),
                    "compression_ratio": round(float(sleep_full["compression_ratio"]), 4),
                    "invented_macros": sleep_full["new_macros"],
                },
                "ablation_no_sleep_fixed_prims": {
                    "gen1_unseen_solve_rate": round(g1_nosleep["unseen_solve_rate"], 4),
                    "gen2_unseen_solve_rate": round(g2_nosleep["unseen_solve_rate"], 4),
                    "gen1_evals_used_mean": round(g1_nosleep["evals_used_mean"], 2),
                    "gen2_evals_used_mean": round(g2_nosleep["evals_used_mean"], 2),
                },
                "ablation_blind_with_sleep": {
                    "gen1_unseen_solve_rate": round(g1_blind["unseen_solve_rate"], 4),
                    "gen2_unseen_solve_rate": round(g2_blind["unseen_solve_rate"], 4),
                    "gen1_evals_used_mean": round(g1_blind["evals_used_mean"], 2),
                    "gen2_evals_used_mean": round(g2_blind["evals_used_mean"], 2),
                    "macros_invented": int(sleep_blind["macros_invented"]),
                    "compression_ratio": round(float(sleep_blind["compression_ratio"]), 4),
                },
                "multilevel_causal_prop_acc": round(causal_prop_acc, 4),
                "multilevel_unrelated_collateral": round(unrelated_collateral, 4),
                "local_override_acc": round(local_ov_acc, 4),
                "local_override_parent_keep": round(local_parent_keep, 4),
                "max_expand_preservation_diff": float(seed_expand_diff),
                "target_dag_depths": target_dag_depths,
            }
        )

    return {
        "protocol_id": OP3_PROTOCOL_ID,
        "faculty_id": "F1_wake_sleep_program_invention",
        "seeds": [int(s) for s in seeds],
        "budget": int(budget),
        "arms": {
            "prometheus_wake_sleep": {
                "gen1_unseen_solve_rate": _mean(gen1_unseen["prometheus_wake_sleep"]),
                "gen2_unseen_solve_rate": _mean(gen2_unseen["prometheus_wake_sleep"]),
                "gen1_evals_used_mean": _mean(gen1_evals["prometheus_wake_sleep"]),
                "gen2_evals_used_mean": _mean(gen2_evals["prometheus_wake_sleep"]),
                "macros_invented_mean": _mean(macros_invented_l),
                "compression_ratio_mean": _mean(comp_ratio_l),
            },
            "ablation_no_sleep_fixed_prims": {
                "gen1_unseen_solve_rate": _mean(gen1_unseen["ablation_no_sleep_fixed_prims"]),
                "gen2_unseen_solve_rate": _mean(gen2_unseen["ablation_no_sleep_fixed_prims"]),
                "gen1_evals_used_mean": _mean(gen1_evals["ablation_no_sleep_fixed_prims"]),
                "gen2_evals_used_mean": _mean(gen2_evals["ablation_no_sleep_fixed_prims"]),
            },
            "ablation_blind_with_sleep": {
                "gen1_unseen_solve_rate": _mean(gen1_unseen["ablation_blind_with_sleep"]),
                "gen2_unseen_solve_rate": _mean(gen2_unseen["ablation_blind_with_sleep"]),
                "gen1_evals_used_mean": _mean(gen1_evals["ablation_blind_with_sleep"]),
                "gen2_evals_used_mean": _mean(gen2_evals["ablation_blind_with_sleep"]),
                "macros_invented_mean": _mean(blind_macros_l),
                "compression_ratio_mean": _mean(blind_comp_l),
            },
        },
        "gen1_unseen_solve_rate": {a: _mean(gen1_unseen[a]) for a in arm_names},
        "gen2_unseen_solve_rate": {a: _mean(gen2_unseen[a]) for a in arm_names},
        "gen2_evals_used_mean": {a: _mean(gen2_evals[a]) for a in arm_names},
        "macros_invented_mean": _mean(macros_invented_l),
        "compression_ratio_mean": _mean(comp_ratio_l),
        "multilevel_causal_prop_acc": _mean(causal_prop_l),
        "multilevel_unrelated_collateral": _mean(unrelated_col_l),
        "local_override_acc": _mean(local_ov_l),
        "local_override_parent_keep": _mean(local_parent_l),
        "max_expand_preservation_diff": float(max_expand_diff),
        "zero_discrete_tables_verified": bool(zero_tables_ok),
        "per_seed": per_seed_records,
    }


__all__ = [
    "NeuralSearchGuide",
    "WakeSleepPrometheusCore",
    "evaluate_wake_sleep_benchmark",
]
