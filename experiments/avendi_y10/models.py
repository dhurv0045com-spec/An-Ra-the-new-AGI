"""Learned state executors and matched training objectives for Avendi Y10.

The register executor keeps addressable recurrent slots.  Its transition and
write gate are shared across instruction positions; no program history is
retained outside those slots.  Graph batches use the same learned executor
with table-derived candidate entities as structured instruction features.
"""
from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ARMS = ("endpoint", "final-vector", "dense", "sham", "dense-shuffled",
        "final-vector-shuffled", "gru", "bypass", "corrective", "clean")
WIDTH = 96
N_REGISTERS = 8
N_ENTITIES = 128


def _seeded(seed: int) -> None:
    torch.manual_seed(int(seed))


class SlotExecutor(nn.Module):
    """Shared, learned transition over explicit addressable state slots."""
    def __init__(self, world: str, seed: int, width: int = WIDTH, arm: str = "dense"):
        super().__init__()
        _seeded(seed)
        self.world, self.arm, self.width = world, arm, width
        self.n_slots = N_REGISTERS if world == "register" else 2
        if arm == "gru":
            self.op_embed = nn.Embedding(8, width)
            self.addr_embed = nn.Embedding(max(N_REGISTERS, N_ENTITIES), width)
            # Five layers bring the monolithic baseline within 5% of the
            # addressable executor's parameter count.
            self.context = nn.Linear(16, width)
            self.monolithic = nn.GRU(width, width, num_layers=5, batch_first=True)
            self.monolithic_head = nn.Linear(width, 2)
            return
        self.op_embed = nn.Embedding(8, width)
        self.addr_embed = nn.Embedding(max(N_REGISTERS, N_ENTITIES), width)
        self.slot_embed = nn.Embedding(self.n_slots, width)
        self.bit_embed = nn.Embedding(2, width)
        self.entity_embed = nn.Embedding(N_ENTITIES, width)
        self.instruction = nn.Sequential(nn.Linear(width * 10, width), nn.GELU(), nn.Linear(width, width))
        self.candidate = nn.GRUCell(width * 2, width)
        self.write_gate = nn.Sequential(nn.Linear(width * 3, width), nn.GELU(), nn.Linear(width, 1))
        self.route_role_bias = nn.Linear(width, 5)
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))
        self.answer_head = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 2))
        # The bypass is deliberately a separate, small direct input-to-answer route.
        self.bypass = nn.Sequential(nn.Linear(24, width), nn.GELU(), nn.Linear(width, 2))
        self.verifier = nn.Sequential(nn.Linear(width * 3 + 8, width), nn.GELU(), nn.Linear(width, 1))

    def _initial_slots(self, batch: Mapping[str, Tensor]) -> Tensor:
        init = batch["init"].long()
        b, s = init.shape
        ix = torch.arange(s, device=init.device)
        if self.world == "register":
            return self.bit_embed(init.clamp(0, 1)) + self.slot_embed(ix)[None]
        return F.one_hot(init.clamp(0, N_ENTITIES - 1), num_classes=N_ENTITIES).to(self.entity_embed.weight.dtype)

    def forward(self, batch: Mapping[str, Tensor], *, cut: int | None = None,
                slot: int | None = None, donor: Tensor | None = None) -> dict[str, Tensor]:
        if self.arm == "gru":
            return self._forward_gru(batch)
        ops = batch["ops"].long()
        b, steps, _ = ops.shape
        state = self._initial_slots(batch)
        all_states: list[Tensor] = []
        all_slots: list[Tensor] = []
        if not isinstance(cut, Tensor) and cut == 0 and donor is not None:
            state = state.clone(); state[:, int(slot or 0)] = donor
        for t in range(steps):
            row = ops[:, t]
            opcode, args = row[:, 0], row[:, 1:]
            if self.world == "register":
                safe = args.clamp(0, self.n_slots - 1)
                arg_states = torch.stack([state.gather(1, safe[:, j:j+1, None].expand(-1, 1, self.width)).squeeze(1)
                                          for j in range(4)], dim=1)
                opv = self.op_embed(opcode.clamp(0, 7))
                arg_emb = self.addr_embed(safe).flatten(1)
                argv = arg_states.flatten(1)
                ctx = self.instruction(torch.cat((opv, arg_emb, argv, state.mean(1)), dim=-1))
                target = safe[:, 0]
                target_vec = self.addr_embed(target)
                proposals = self.candidate(torch.cat((state, ctx[:, None].expand(-1, self.n_slots, -1)), dim=-1).reshape(-1, self.width * 2),
                                           state.reshape(-1, self.width)).reshape(b, self.n_slots, self.width)
                slot_ids = torch.arange(self.n_slots, device=state.device)
                slot_vec = self.slot_embed(slot_ids)[None].expand(b, -1, -1)
                match = slot_vec * target_vec[:, None]
                gate = self.write_gate(torch.cat((state, target_vec[:, None].expand(-1, self.n_slots, -1), match), dim=-1)).sigmoid()
                state = gate * proposals + (1 - gate) * state
            else:
                state = self._graph_step(batch, state, opcode, args)
            if isinstance(cut, Tensor):
                affected = (cut == t + 1)[:,None] & (torch.arange(self.n_slots,device=state.device)[None] == slot[:,None])
                state = torch.where(affected[:,:,None], donor[:,None,:], state)
            elif cut == t + 1 and donor is not None:
                state = state.clone(); state[:, int(slot or 0)] = donor
            all_slots.append(state)
            all_states.append(state.clamp_min(1e-8).log() if self.world == "graph" else self.value_head(state))
        slot_seq = torch.stack(all_slots, dim=1) if all_slots else state[:, None]
        state_seq = torch.stack(all_states, dim=1) if all_states else (state.clamp_min(1e-8).log() if self.world == "graph" else self.value_head(state))[:, None]
        query = batch["query"].long().clamp(0, self.n_slots - 1)
        qslot = state.gather(1, query[:, None, None].expand(-1, 1, state.shape[-1])).squeeze(1)
        if self.world == "register":
            logits = self.value_head(qslot)
        else:
            logits = qslot.clamp_min(1e-8).log()
        if self.arm == "bypass":
            flat = batch["init"].float().reshape(b, -1)
            if flat.shape[1] < 8:
                flat = F.pad(flat, (0, 8 - flat.shape[1]))
            qhot = F.one_hot(query, num_classes=8).float()
            op_hist = F.one_hot(ops[..., 0].clamp(0, 7), 8).float().mean(1)
            logits = logits + self.bypass(torch.cat((flat, qhot, op_hist), -1))
        return {"logits": logits, "states": state_seq, "slots": slot_seq}

    def _graph_step(self, batch: Mapping[str, Tensor], state: Tensor, opcode: Tensor, args: Tensor) -> Tensor:
        """Differentiable table routing over explicit entity distributions."""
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
        # Scatter source probability mass directly to mapped target IDs.
        cand_a = torch.zeros_like(cur).scatter_add(1, rows_a.clamp(0, N_ENTITIES - 1), cur[:, :n])
        cand_b = torch.zeros_like(cur).scatter_add(1, rows_b.clamp(0, N_ENTITIES - 1), cur[:, :n])
        mem_a = torch.zeros_like(mem).scatter_add(1, rows_a.clamp(0, N_ENTITIES - 1), mem[:, :n])
        cand = torch.stack((cur, mem, cand_a, cand_b, mem_a), dim=1)
        emb = self.entity_embed.weight[:N_ENTITIES]
        cfeat = cand @ emb
        tag_mem = (mem * tags).sum(-1, keepdim=True)
        tag_feat = ((1 - tag_mem) * self.bit_embed.weight[0] + tag_mem * self.bit_embed.weight[1])
        opv = self.op_embed(opcode.clamp(0, 7))
        relfeat = self.addr_embed(args[:, :2].long().clamp(0, k - 1)).flatten(1)
        # Keep a fixed ten-width context input across worlds.
        context = torch.cat((opv, relfeat, cfeat.mean(1), tag_feat, self.entity_embed.weight.new_zeros((b, 5 * self.width))), -1)
        ctx = self.instruction(context)
        scores = (cfeat * ctx[:, None]).sum(-1) / (self.width ** .5)
        scores = scores + self.route_role_bias(ctx)
        route = scores.softmax(-1)
        proposed_cur = (route[:, :, None] * cand).sum(1)
        # The memory-write action is predicted from the same learned instruction
        # context and memory state. There is no threshold or decoded entity ID.
        memfeat = mem @ emb
        slot_vec = self.slot_embed(torch.tensor([0, 1], device=state.device))[None].expand(b, -1, -1)
        gate_in = torch.cat((memfeat[:, None].expand(-1, 2, -1), ctx[:, None].expand(-1, 2, -1), slot_vec), -1)
        write = self.write_gate(gate_in).sigmoid()
        # op 1 selects a memory write through its learned gate; all op meanings
        # remain trainable from trajectory labels.
        new_mem = write[:, 1] * cur + (1 - write[:, 1]) * mem
        new_cur = write[:, 0] * proposed_cur + (1 - write[:, 0]) * cur
        return torch.stack((new_cur, new_mem), dim=1)

    def _forward_gru(self, batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
        ops = batch["ops"].long()
        context = torch.cat((batch["init"].float(), F.one_hot(batch["query"],8).float()),1)
        x = self.op_embed(ops[..., 0]) + self.context(context)[:,None]
        for arg in range(4):
            x = x + self.addr_embed(ops[..., arg+1] + 8*arg).roll(11*arg,-1)
        h, _ = self.monolithic(x)
        logits = self.monolithic_head(h[:, -1])
        # GRU is intentionally monolithic; per-step states are hidden summaries.
        states = self.monolithic_head(h).unsqueeze(2)
        return {"logits": logits, "states": states, "slots": h.unsqueeze(2)}


def build(world: str, arm: str, seed: int) -> SlotExecutor:
    """Create a fresh model. Corrective/clean are dense models with a verifier."""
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
    """Endpoint objective plus the registered trajectory label schedule."""
    out = model(batch)
    y = batch["y"].long()
    endpoint = F.cross_entropy(out["logits"].float(), y)
    if arm in {"endpoint", "bypass", "gru"}:
        return endpoint
    gold = batch["trace"].long()
    pred = out["states"]
    if pred.shape[2] != gold.shape[2]:
        # Monolithic GRU is exempt from explicit slot supervision.
        return endpoint
    if arm in {"final-vector", "final-vector-shuffled"}:
        traj = F.cross_entropy(pred[:, -1].reshape(-1, pred.shape[-1]).float(), gold[:, -1].reshape(-1))
    elif arm == "sham":
        # Batch-local trajectory permutation, stratified by sequence depth and current
        # instruction opcode. The permutation is deterministic for this update.
        target = _sham_trajectory(batch, gold, step)
        traj = F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(), target.reshape(-1))
    else:
        traj = F.cross_entropy(pred.reshape(-1, pred.shape[-1]).float(), gold.reshape(-1))
    total = endpoint + 0.5 * traj
    if arm in {"corrective", "clean"}:
        # Train the verifier on clean transitions and injected state faults.
        # Training uses stale-value/noise faults at a deterministic position;
        # recovery() evaluates different positions and stale/wrong-destination
        # fault mixes. No contradiction flag enters the verifier features.
        with torch.no_grad():
            slots = out["slots"]
            b, t, s, h = slots.shape
            if t:
                cut = 1 + 2 * (int(step) % max(1,t//2))
                ti = min(cut - 1, batch["ops"].shape[1] - 1)
                prev = model._initial_slots(batch) if cut == 1 else slots[:, cut - 2]
                clean_result = slots[:, cut - 1]
                target = batch["ops"][:, ti, 1].long().clamp(0, s - 1)
                prev_target = prev.gather(1, target[:, None, None].expand(-1, 1, h)).squeeze(1)
                clean_target = clean_result.gather(1, target[:, None, None].expand(-1, 1, h)).squeeze(1)
                opcode = batch["ops"][:, ti, 0].long().clamp(0, 6)
                inst = torch.cat((F.one_hot(opcode, 7).float(), target.float()[:, None] / max(1, s - 1)), -1)
                # Fault type is intentionally absent from the input.
                fault_rng = torch.Generator(device=prev.device).manual_seed(step + 29)
                donor_rows = torch.randperm(b, generator=fault_rng, device=prev.device)
                noise = torch.randn(prev_target.shape, generator=fault_rng, device=prev.device, dtype=prev.dtype) * 0.05
                # Train on cross-case stale/corrupted values; heldout recovery uses
                # within-case stale writes and wrong-register destinations.
                corrupt = clean_target[donor_rows] + noise
                clean_feat = torch.cat((prev_target, clean_target, clean_target - prev_target, inst), -1)
                fault_feat = torch.cat((prev_target, corrupt, corrupt - prev_target, inst), -1)
                if arm == "corrective":
                    feats = torch.cat((clean_feat, fault_feat), 0)
                    labels = torch.cat((torch.zeros(b, device=prev.device), torch.ones(b, device=prev.device)))
                else:
                    feats = torch.cat((clean_feat, clean_feat), 0)
                    labels = torch.zeros(2*b, device=prev.device)
        verifier_logits = model.verifier(feats).squeeze(-1)
        total = total + F.binary_cross_entropy_with_logits(verifier_logits.float(), labels.float())
    return total


def diagnostics(model: SlotExecutor, batch: Mapping[str, Tensor], arm: str) -> dict[str, Any]:
    """Return JSON-safe gradient norm and cosine diagnostics on a fixed batch."""
    model.zero_grad(set_to_none=True)
    out = model(batch)
    endpoint = F.cross_entropy(out["logits"].float(), batch["y"].long())
    endpoint_grads = torch.autograd.grad(endpoint, tuple(model.parameters()), retain_graph=True, allow_unused=True)
    dense = loss(model, batch, "dense", 0)
    dense_grads = torch.autograd.grad(dense, tuple(model.parameters()), allow_unused=True)
    def vec(gs):
        return torch.cat([(g.detach().float().flatten() if g is not None else torch.zeros_like(p).flatten())
                          for g, p in zip(gs, model.parameters())])
    a, b = vec(endpoint_grads), vec(dense_grads)
    cosine = F.cosine_similarity(a, b, dim=0)
    sham_target = _sham_trajectory(batch, batch["trace"].long(), 0)
    accidental = int((sham_target == batch["trace"].long()).sum().item())
    labels = int(batch["trace"].numel())
    return {"endpoint_grad_norm": float(a.norm().item()), "dense_grad_norm": float(b.norm().item()),
            "endpoint_dense_grad_cosine": float(cosine.item()),
            "sham_accidental_matches": accidental, "sham_label_count": labels}


def recovery(model: SlotExecutor, batch: Mapping[str, Tensor], seed: int) -> dict[str, Tensor]:
    """Inject deterministic heldout faults, resume the suffix, and score policies.

    Even rows receive a fault; odd rows are clean controls. The cut positions
    and corruption modes differ from the verifier's loss-time training fixture.
    """
    dev = batch["init"].device
    b = batch["init"].shape[0]
    if model.world != "register":
        raise ValueError("C recovery is registered for the register world")
    model.eval()
    with torch.no_grad():
        clean_out = model(batch)
        clean_pred = clean_out["logits"].argmax(-1)
        slots = clean_out["slots"]
        steps, nslots = slots.shape[1], slots.shape[2]
        if steps < 2:
            raise ValueError("recovery requires at least two executed instructions")
        faults = (torch.arange(b, device=dev) % 2 == 0)
        cuts = 2 * (1 + ((torch.arange(b, device=dev)//2 + int(seed)) % max(1,(steps-1)//2)))
        ti = cuts - 1
        rows = torch.arange(b, device=dev)
        target = batch["ops"][rows, ti, 1].long().clamp(0, nslots - 1)
        prev = slots[rows, cuts-2, target]
        true_after = slots[rows, ti, target]
        # Alternate stale writes and wrong-destination copies. Perturbations only
        # affect the causal slot passed to the learned suffix executor.
        donor = prev.clone()
        mode = (torch.arange(b, device=dev)//2) % 2
        wrong = slots[rows, ti, (target + 1) % nslots, :]
        donor = torch.where((mode == 1)[:, None], wrong, donor)
        inst = torch.cat((F.one_hot(batch["ops"][rows, ti, 0].long().clamp(0, 6), 7).float(),
                          target.float()[:, None] / max(1, nslots - 1)), -1)
        feature_result = torch.where(faults[:, None], donor, true_after)
        features = torch.cat((prev, feature_result, feature_result - prev, inst), -1)
        score = model.verifier(features).squeeze(-1)
        policy_action = score.sigmoid() >= 0.5
        faulty_pred = model(batch, cut=torch.where(faults,cuts,0), slot=target,
                            donor=donor)["logits"].argmax(-1)
        never_action = torch.zeros(b, dtype=torch.bool, device=dev)
        always_action = torch.ones_like(never_action)
        policy_rate = policy_action[faults].float().mean() if faults.any() else torch.tensor(0., device=dev)
        random_action = torch.rand(b, generator=torch.Generator(device=dev).manual_seed(int(seed) + 1907), device=dev) < policy_rate
        actions = torch.stack((never_action, always_action, random_action, policy_action), 1)
        baseline_predictions = faulty_pred
        predictions = torch.where(actions, clean_pred[:, None], baseline_predictions[:, None])
        correct = predictions.eq(batch["y"].long()[:, None])
        reward = correct.float() - 0.05 * actions.float()
        clean = ~faults
        fault_utility = reward[:, 3] * faults.float()
        learned_clean_acc = correct[:, 3].float() * clean.float()
        false_restart = policy_action.float() * clean.float()
        return {"actions": actions, "reward": reward, "clean_cost": actions.float() * clean[:, None].float(),
                "fault_mask": faults, "clean_mask": clean, "verifier_logits": score,
                "predictions": predictions, "utility": fault_utility,
                "clean_accuracy": learned_clean_acc, "false_restart": false_restart,
                "never": reward[:, 0] * faults.float(), "always": reward[:, 1] * faults.float(),
                "random": reward[:, 2] * faults.float(), "faulty_prediction": faulty_pred,
                "restart_prediction": clean_pred, "fault_result": feature_result,
                "fault_prev": prev, "fault_instruction": inst}
