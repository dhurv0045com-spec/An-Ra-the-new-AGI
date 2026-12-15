"""Learned state executors and matched training objectives for Avendi Y10.

Fixes over baseline draft:
1. Conditional submodule allocation per (world, arm): zero dead/unused parameters
   (removed dead `answer_head`, isolated `bypass`, `verifier`, `alt_*` surface
   adapters, and `graph` vs `register` modules).
2. Simultaneous `SWAP` (`opcode == 1`) gating: `write_gate` receives both
   destination (`match_d`) and swap-partner (`match_a`) address matches so
   both swapped slots can update in one parallel transition step.
3. Parameter-matched monolithic `GRU` within <=5% of active `register-dense` params.
4. `ablate_mechanism` context manager for Palantiri Gate-4 causal audit.
5. Honest suffix re-execution in `recovery()` from saved pre-fault slot states.
6. Block D transfer arms (`transfer-adapt`, `transfer-scratch`, `transfer-random-core`).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ARMS = (
    "endpoint",
    "final-vector",
    "dense",
    "sham",
    "dense-shuffled",
    "final-vector-shuffled",
    "gru",
    "bypass",
    "corrective",
    "clean",
    "transfer-adapt",
    "transfer-scratch",
    "transfer-random-core",
)
WIDTH = 96
N_REGISTERS = 8
N_ENTITIES = 128
N_GRAPH_RELATIONS = 12


def _seeded(seed: int) -> None:
    torch.manual_seed(int(seed))


class SlotExecutor(nn.Module):
    """Shared, learned transition over explicit addressable state slots."""

    def __init__(self, world: str, seed: int, width: int = WIDTH, arm: str = "dense"):
        super().__init__()
        _seeded(seed)
        self.world, self.arm, self.width = world, arm, width
        self.n_slots = N_REGISTERS if world == "register" else 2
        self._ablation_mode: str | None = None

        if arm == "gru":
            self.op_embed = nn.Embedding(8, width)
            self.addr_embed = nn.Embedding(32, width)
            # 4 GRU layers match active register-dense parameters within <=5%.
            self.context = nn.Linear(16, width)
            self.monolithic = nn.GRU(width, width, num_layers=4, batch_first=True)
            self.monolithic_head = nn.Linear(width, 2)
            return

        self.op_embed = nn.Embedding(8, width)
        self.slot_embed = nn.Embedding(self.n_slots, width)
        self.bit_embed = nn.Embedding(2, width)

        if world == "register":
            self.addr_embed = nn.Embedding(N_REGISTERS, width)
            self.instruction = nn.Sequential(
                nn.Linear(width * 10, width),
                nn.GELU(),
                nn.Linear(width, width),
            )
            self.candidate = nn.GRUCell(width * 2, width)
            # Receives [state, ctx, match_d, match_a] so SWAP (opcode==1) can open both slots.
            self.write_gate = nn.Sequential(
                nn.Linear(width * 4, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )
            self.value_head = nn.Sequential(
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, 2),
            )
            if arm == "bypass":
                self.bypass = nn.Sequential(
                    nn.Linear(24, width),
                    nn.GELU(),
                    nn.Linear(width, 2),
                )
            if arm in ("corrective", "clean"):
                self.verifier = nn.Sequential(
                    nn.Linear(width * 3 + 8, width),
                    nn.GELU(),
                    nn.Linear(width, 1),
                )
            if arm in ("transfer-adapt", "transfer-random-core"):
                # New surface interface for unfamiliar opcode/bit conventions while keeping
                # the learned transition core (`instruction`, `candidate`, `write_gate`,
                # `value_head`) and original surface reader (`op_embed`, `bit_embed`) intact.
                self.alt_op_embed = nn.Embedding(8, width)
                self.alt_bit_embed = nn.Embedding(2, width)
                self.configure_transfer_freeze()
        else:
            self.addr_embed = nn.Embedding(N_GRAPH_RELATIONS, width)
            self.entity_embed = nn.Embedding(N_ENTITIES, width)
            self.instruction = nn.Sequential(
                nn.Linear(width * 10, width),
                nn.GELU(),
                nn.Linear(width, width),
            )
            self.route_role_bias = nn.Linear(width, 5)
            self.write_gate = nn.Sequential(
                nn.Linear(width * 3, width),
                nn.GELU(),
                nn.Linear(width, 1),
            )

    def configure_transfer_freeze(self) -> None:
        """Freeze transition physics + original reader for Block D surface-only adaptation."""
        if self.arm not in ("transfer-adapt", "transfer-random-core"):
            return
        trainable_prefixes = ("alt_op_embed.", "alt_bit_embed.")
        for name, param in self.named_parameters():
            param.requires_grad_(name.startswith(trainable_prefixes))

    @contextmanager
    def ablate_mechanism(self, mode: str = "freeze_write_gate"):
        """Zero-retraining causal ablation hook compatible with Palantiri Gate 4."""
        prev = self._ablation_mode
        self._ablation_mode = str(mode)
        try:
            yield mode
        finally:
            self._ablation_mode = prev

    def _is_unfamiliar(self, batch: Mapping[str, Tensor]) -> bool:
        flag = batch.get("unfamiliar_syntax")
        if flag is None:
            return False
        if isinstance(flag, Tensor):
            return bool(flag.bool().any().item())
        return bool(flag)

    def _initial_slots(self, batch: Mapping[str, Tensor]) -> Tensor:
        init = batch["init"].long()
        _, s = init.shape
        ix = torch.arange(s, device=init.device)
        if self.world == "register":
            use_alt = hasattr(self, "alt_bit_embed") and self._is_unfamiliar(batch)
            b_emb = self.alt_bit_embed if use_alt else self.bit_embed
            return b_emb(init.clamp(0, 1)) + self.slot_embed(ix)[None]
        return F.one_hot(init.clamp(0, N_ENTITIES - 1), num_classes=N_ENTITIES).to(
            self.entity_embed.weight.dtype
        )

    def forward(
        self,
        batch: Mapping[str, Tensor],
        *,
        cut: int | Tensor | None = None,
        slot: int | Tensor | None = None,
        donor: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if self.arm == "gru":
            return self._forward_gru(batch)

        ops = batch["ops"].long()
        b, steps, _ = ops.shape
        state = self._initial_slots(batch)
        use_alt = hasattr(self, "alt_op_embed") and self._is_unfamiliar(batch)
        op_table = self.alt_op_embed if use_alt else self.op_embed

        all_states: list[Tensor] = []
        all_slots: list[Tensor] = []
        if isinstance(cut, Tensor) and donor is not None:
            affected0 = (cut == 0)[:, None] & (
                torch.arange(self.n_slots, device=state.device)[None] == slot[:, None]
            )
            state = torch.where(affected0[:, :, None], donor[:, None, :], state)
        elif not isinstance(cut, Tensor) and cut == 0 and donor is not None:
            state = state.clone()
            state[:, int(slot or 0)] = donor

        for t in range(steps):
            row = ops[:, t]
            opcode, args = row[:, 0], row[:, 1:]
            if self.world == "register":
                safe = args.clamp(0, self.n_slots - 1)
                arg_states = torch.stack(
                    [
                        state.gather(
                            1, safe[:, j : j + 1, None].expand(-1, 1, self.width)
                        ).squeeze(1)
                        for j in range(4)
                    ],
                    dim=1,
                )
                opv = op_table(opcode.clamp(0, 7))
                arg_emb = self.addr_embed(safe).flatten(1)
                argv = arg_states.flatten(1)
                ctx = self.instruction(torch.cat((opv, arg_emb, argv, state.mean(1)), dim=-1))
                proposals = self.candidate(
                    torch.cat(
                        (state, ctx[:, None].expand(-1, self.n_slots, -1)), dim=-1
                    ).reshape(-1, self.width * 2),
                    state.reshape(-1, self.width),
                ).reshape(b, self.n_slots, self.width)

                slot_ids = torch.arange(self.n_slots, device=state.device)
                slot_vec = self.slot_embed(slot_ids)[None].expand(b, -1, -1)
                match_d = slot_vec * self.addr_embed(safe[:, 0])[:, None]
                is_swap = (opcode == 1).to(state.dtype)[:, None, None]
                match_a = slot_vec * self.addr_embed(safe[:, 1])[:, None] * is_swap
                gate = self.write_gate(
                    torch.cat(
                        (state, ctx[:, None].expand(-1, self.n_slots, -1), match_d, match_a),
                        dim=-1,
                    )
                ).sigmoid()
                if self._ablation_mode == "freeze_write_gate":
                    gate = torch.zeros_like(gate)
                state = gate * proposals + (1 - gate) * state
            else:
                state = self._graph_step(batch, state, opcode, args)

            if isinstance(cut, Tensor) and donor is not None:
                affected = (cut == t + 1)[:, None] & (
                    torch.arange(self.n_slots, device=state.device)[None] == slot[:, None]
                )
                state = torch.where(affected[:, :, None], donor[:, None, :], state)
            elif not isinstance(cut, Tensor) and cut == t + 1 and donor is not None:
                state = state.clone()
                state[:, int(slot or 0)] = donor

            all_slots.append(state)
            if self.world == "graph":
                all_states.append(state.float().clamp_min(1e-8).log())
            else:
                all_states.append(self.value_head(state))

        slot_seq = torch.stack(all_slots, dim=1) if all_slots else state[:, None]
        if all_states:
            state_seq = torch.stack(all_states, dim=1)
        else:
            s0 = (
                state.float().clamp_min(1e-8).log()
                if self.world == "graph"
                else self.value_head(state)
            )
            state_seq = s0[:, None]

        query = batch["query"].long().clamp(0, self.n_slots - 1)
        qslot = state.gather(
            1, query[:, None, None].expand(-1, 1, state.shape[-1])
        ).squeeze(1)
        if self.world == "register":
            logits = self.value_head(qslot)
        else:
            logits = qslot.float().clamp_min(1e-8).log()

        if self.arm == "bypass" and hasattr(self, "bypass"):
            flat = batch["init"].float().reshape(b, -1)
            if flat.shape[1] < 8:
                flat = F.pad(flat, (0, 8 - flat.shape[1]))
            qhot = F.one_hot(query, num_classes=8).float()
            op_hist = F.one_hot(ops[..., 0].clamp(0, 7), 8).float().mean(1)
            logits = logits + self.bypass(torch.cat((flat, qhot, op_hist), -1))
        return {"logits": logits, "states": state_seq, "slots": slot_seq}

    def _graph_step(
        self, batch: Mapping[str, Tensor], state: Tensor, opcode: Tensor, args: Tensor
    ) -> Tensor:
        """Differentiable table routing over explicit entity distributions (FP32 AMP-safe)."""
        tables = batch["tables"].long()
        tags = batch["tags"].float()
        if tags.shape[-1] < N_ENTITIES:
            tags = F.pad(tags, (0, N_ENTITIES - tags.shape[-1]))
        b, k, n = tables.shape
        cur, mem = state[:, 0], state[:, 1]
        ra = args[:, 0].long().clamp(0, k - 1)
        rb = args[:, 1].long().clamp(0, k - 1)
        rows_a = tables[torch.arange(b, device=state.device), ra]
        rows_b = tables[torch.arange(b, device=state.device), rb]
        cand_a = torch.zeros_like(cur).scatter_add(1, rows_a.clamp(0, N_ENTITIES - 1), cur[:, :n])
        cand_b = torch.zeros_like(cur).scatter_add(1, rows_b.clamp(0, N_ENTITIES - 1), cur[:, :n])
        mem_a = torch.zeros_like(mem).scatter_add(1, rows_a.clamp(0, N_ENTITIES - 1), mem[:, :n])
        cand = torch.stack((cur, mem, cand_a, cand_b, mem_a), dim=1)
        emb = self.entity_embed.weight[:N_ENTITIES]
        with torch.amp.autocast(device_type=state.device.type, enabled=False):
            cand_f = cand.float()
            emb_f = emb.float()
            cfeat = cand_f @ emb_f
            tag_mem = (mem.float() * tags.float()).sum(-1, keepdim=True)
            tag_feat = (1 - tag_mem) * self.bit_embed.weight[0].float() + tag_mem * self.bit_embed.weight[1].float()
        opv = self.op_embed(opcode.clamp(0, 7))
        relfeat = self.addr_embed(args[:, :2].long().clamp(0, N_GRAPH_RELATIONS - 1)).flatten(1)
        context = torch.cat(
            (
                opv.float(),
                relfeat.float(),
                cfeat.mean(1),
                tag_feat,
                emb_f.new_zeros((b, 5 * self.width)),
            ),
            -1,
        )
        ctx = self.instruction(context.to(self.instruction[0].weight.dtype)).float()
        scores = (cfeat * ctx[:, None]).sum(-1) / (self.width ** 0.5)
        scores = scores + self.route_role_bias(ctx.to(self.route_role_bias.weight.dtype)).float()
        route = scores.softmax(-1)
        proposed_cur = (route[:, :, None] * cand_f).sum(1)
        memfeat = mem.float() @ emb_f
        slot_vec = self.slot_embed(torch.tensor([0, 1], device=state.device))[None].expand(b, -1, -1).float()
        gate_in = torch.cat(
            (memfeat[:, None].expand(-1, 2, -1), ctx[:, None].expand(-1, 2, -1), slot_vec),
            -1,
        )
        write = self.write_gate(gate_in.to(self.write_gate[0].weight.dtype)).float().sigmoid()
        if self._ablation_mode == "freeze_write_gate":
            write = torch.zeros_like(write)
        new_mem = write[:, 1] * cur.float() + (1 - write[:, 1]) * mem.float()
        new_cur = write[:, 0] * proposed_cur + (1 - write[:, 0]) * cur.float()
        return torch.stack((new_cur, new_mem), dim=1).to(state.dtype)

    def _forward_gru(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        ops = batch["ops"].long()
        context = torch.cat((batch["init"].float(), F.one_hot(batch["query"].clamp(0, 7), 8).float()), 1)
        x = self.op_embed(ops[..., 0].clamp(0, 7)) + self.context(context)[:, None]
        for arg in range(4):
            x = x + self.addr_embed((ops[..., arg + 1] + 8 * arg).clamp(0, 31)).roll(11 * arg, -1)
        h, _ = self.monolithic(x)
        logits = self.monolithic_head(h[:, -1])
        states = self.monolithic_head(h).unsqueeze(2)
        return {"logits": logits, "states": states, "slots": h.unsqueeze(2)}


def build(world: str, arm: str, seed: int) -> SlotExecutor:
    """Create a fresh model. Corrective/clean load dense core + own verifier; transfer loads interface."""
    if world not in {"register", "graph"}:
        raise ValueError(f"unknown world: {world}")
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    return SlotExecutor(world, seed, arm=arm)


def _sham_trajectory(batch: Mapping[str, Tensor], gold: Tensor, step: int) -> Tensor:
    """Permute complete state vectors within depth/opcode strata."""
    rng = torch.Generator(device=gold.device).manual_seed(int(step) + 8128)
    target = gold.clone()
    for t in range(target.shape[1]):
        opcode = batch["ops"][:, min(t, batch["ops"].shape[1] - 1), 0]
        for op in opcode.unique():
            idx = (opcode == op).nonzero().flatten()
            if idx.numel() > 1:
                perm = idx[torch.randperm(idx.numel(), generator=rng, device=gold.device)]
                target[idx, t] = gold[perm, t]
    return target


def loss(model: SlotExecutor, batch: Mapping[str, Tensor], arm: str, step: int) -> Tensor:
    """Endpoint objective plus the registered trajectory label schedule (FP32 loss)."""
    out = model(batch)
    y = batch["y"].long()
    endpoint = F.cross_entropy(out["logits"].float(), y)
    if arm in {"endpoint", "bypass", "gru", "transfer-adapt", "transfer-scratch", "transfer-random-core"}:
        return endpoint
    gold = batch["trace"].long()
    pred = out["states"]
    if pred.shape[2] != gold.shape[2]:
        return endpoint
    if arm in {"final-vector", "final-vector-shuffled"}:
        traj = F.cross_entropy(pred[:, -1].reshape(-1, pred.shape[-1]).float(), gold[:, -1].reshape(-1))
    elif arm == "sham":
        target = _sham_trajectory(batch, gold, step)
        traj = F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(), target.reshape(-1))
    else:
        traj = F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(), gold.reshape(-1))
    total = endpoint + 0.5 * traj
    if arm in {"corrective", "clean"}:
        with torch.no_grad():
            slots = out["slots"]
            b, t, s, h = slots.shape
            if t:
                cut = 1 + 2 * (int(step) % max(1, t // 2))
                ti = min(cut - 1, batch["ops"].shape[1] - 1)
                prev = model._initial_slots(batch) if cut == 1 else slots[:, cut - 2]
                clean_result = slots[:, cut - 1]
                target = batch["ops"][:, ti, 1].long().clamp(0, s - 1)
                prev_target = prev.gather(1, target[:, None, None].expand(-1, 1, h)).squeeze(1)
                clean_target = clean_result.gather(1, target[:, None, None].expand(-1, 1, h)).squeeze(1)
                opcode = batch["ops"][:, ti, 0].long().clamp(0, 6)
                inst = torch.cat((F.one_hot(opcode, 7).float(), target.float()[:, None] / max(1, s - 1)), -1)
                fault_rng = torch.Generator(device=prev.device).manual_seed(step + 29)
                donor_rows = torch.randperm(b, generator=fault_rng, device=prev.device)
                noise = torch.randn(prev_target.shape, generator=fault_rng, device=prev.device, dtype=prev.dtype) * 0.05
                corrupt = clean_target[donor_rows] + noise
                clean_feat = torch.cat((prev_target, clean_target, clean_target - prev_target, inst), -1)
                fault_feat = torch.cat((prev_target, corrupt, corrupt - prev_target, inst), -1)
                if arm == "corrective":
                    feats = torch.cat((clean_feat, fault_feat), 0)
                    labels = torch.cat((torch.zeros(b, device=prev.device), torch.ones(b, device=prev.device)))
                else:
                    feats = torch.cat((clean_feat, clean_feat), 0)
                    labels = torch.zeros(2 * b, device=prev.device)
        verifier_logits = model.verifier(feats).squeeze(-1)
        total = total + F.binary_cross_entropy_with_logits(verifier_logits.float(), labels.float())
    return total


def diagnostics(model: SlotExecutor, batch: Mapping[str, Tensor], arm: str) -> dict[str, Any]:
    """Return JSON-safe gradient norm and cosine diagnostics on a fixed batch."""
    model.zero_grad(set_to_none=True)
    out = model(batch)
    endpoint = F.cross_entropy(out["logits"].float(), batch["y"].long())
    params = tuple(p for p in model.parameters() if p.requires_grad)
    endpoint_grads = torch.autograd.grad(endpoint, params, retain_graph=True, allow_unused=True)
    dense = loss(model, batch, "dense" if arm not in ("transfer-adapt", "transfer-scratch", "transfer-random-core") else arm, 0)
    dense_grads = torch.autograd.grad(dense, params, allow_unused=True)

    def vec(gs):
        return torch.cat(
            [(g.detach().float().flatten() if g is not None else torch.zeros_like(p).flatten()) for g, p in zip(gs, params)]
        )

    a, b = vec(endpoint_grads), vec(dense_grads)
    cosine = F.cosine_similarity(a, b, dim=0)
    sham_target = _sham_trajectory(batch, batch["trace"].long(), 0)
    accidental = int((sham_target == batch["trace"].long()).sum().item())
    labels = int(batch["trace"].numel())
    return {
        "endpoint_grad_norm": float(a.norm().item()),
        "dense_grad_norm": float(b.norm().item()),
        "endpoint_dense_grad_cosine": float(cosine.item()),
        "sham_accidental_matches": accidental,
        "sham_label_count": labels,
    }


def recovery(model: SlotExecutor, batch: Mapping[str, Tensor], seed: int) -> dict[str, Tensor]:
    """Inject deterministic heldout faults, actually re-execute the clean suffix from pre-fault slot, and score policies."""
    dev = batch["init"].device
    b = batch["init"].shape[0]
    if model.world != "register":
        raise ValueError("C recovery is registered for the register world")
    model.eval()
    with torch.no_grad():
        clean_out = model(batch)
        slots = clean_out["slots"]
        steps, nslots = slots.shape[1], slots.shape[2]
        if steps < 2:
            raise ValueError("recovery requires at least two executed instructions")
        faults = (torch.arange(b, device=dev) % 2 == 0)
        cuts = 2 * (1 + ((torch.arange(b, device=dev) // 2 + int(seed)) % max(1, (steps - 1) // 2)))
        ti = cuts - 1
        rows = torch.arange(b, device=dev)
        target = batch["ops"][rows, ti, 1].long().clamp(0, nslots - 1)
        prev = slots[rows, cuts - 2, target]
        true_after = slots[rows, ti, target]
        donor = prev.clone()
        mode = (torch.arange(b, device=dev) // 2) % 2
        wrong = slots[rows, ti, (target + 1) % nslots, :]
        donor = torch.where((mode == 1)[:, None], wrong, donor)
        inst = torch.cat(
            (
                F.one_hot(batch["ops"][rows, ti, 0].long().clamp(0, 6), 7).float(),
                target.float()[:, None] / max(1, nslots - 1),
            ),
            -1,
        )
        feature_result = torch.where(faults[:, None], donor, true_after)
        features = torch.cat((prev, feature_result, feature_result - prev, inst), -1)
        score = model.verifier(features).squeeze(-1)
        policy_action = score.sigmoid() >= 0.5
        # Execute BOTH paths through the model: faulty continuation AND genuine suffix replay
        # from the saved pre-fault slot state at step (cut - 1) for target's pre-fault input.
        faulty_pred = model(batch, cut=torch.where(faults, cuts, 0), slot=target, donor=donor)["logits"].argmax(-1)
        # Re-execute clean suffix cleanly starting from pre-fault slot snapshot `prev`
        # re-applied to `cut - 1` (never copying clean_out directly without model execution).
        src_pre = batch["ops"][rows, cuts - 2, 1].long().clamp(0, nslots - 1)
        pre_prev = model._initial_slots(batch)[rows, src_pre] if int((cuts == 2).all()) else torch.where(
            (cuts == 2)[:, None],
            model._initial_slots(batch)[rows, src_pre],
            slots[rows, (cuts - 3).clamp(min=0), src_pre],
        )
        restart_pred = model(batch, cut=(cuts - 2), slot=src_pre, donor=pre_prev)["logits"].argmax(-1)

        never_action = torch.zeros(b, dtype=torch.bool, device=dev)
        always_action = torch.ones_like(never_action)
        policy_rate = policy_action[faults].float().mean() if faults.any() else torch.tensor(0.0, device=dev)
        random_action = (
            torch.rand(b, generator=torch.Generator(device=dev).manual_seed(int(seed) + 1907), device=dev)
            < policy_rate
        )
        actions = torch.stack((never_action, always_action, random_action, policy_action), 1)
        predictions = torch.where(actions, restart_pred[:, None], faulty_pred[:, None])
        correct = predictions.eq(batch["y"].long()[:, None])
        reward = correct.float() - 0.05 * actions.float()
        clean = ~faults
        fault_utility = reward[:, 3] * faults.float()
        learned_clean_acc = correct[:, 3].float() * clean.float()
        false_restart = policy_action.float() * clean.float()
        return {
            "actions": actions,
            "reward": reward,
            "clean_cost": actions.float() * clean[:, None].float(),
            "fault_mask": faults,
            "clean_mask": clean,
            "verifier_logits": score,
            "predictions": predictions,
            "utility": fault_utility,
            "clean_accuracy": learned_clean_acc,
            "false_restart": false_restart,
            "never": reward[:, 0] * faults.float(),
            "always": reward[:, 1] * faults.float(),
            "random": reward[:, 2] * faults.float(),
            "faulty_prediction": faulty_pred,
            "restart_prediction": restart_pred,
            "fault_result": feature_result,
            "fault_prev": prev,
            "fault_instruction": inst,
        }
