"""Online shared-rank allocation and factual storage on a synthetic task stream."""
import math
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("pareto", "additive", "double", "fixed", "no_shift", "no_replay", "facts_first", "uniform")
D, MAX_RANK, TASKS, FACTS = 16, 16, 32, 64
# Reserve coefficients for every task when pricing an additional shared channel.
RANK_BITS = (D + TASKS) * 32
FACT_BITS = 64  # 32-bit key and value
BUDGET = 10 * RANK_BITS + 16 * FACT_BITS


def gen(seed):
    return torch.Generator().manual_seed(int(seed) % (2**63-1))


def world(seed):
    g = gen(seed)
    basis = torch.linalg.qr(torch.randn(D, D, generator=g)).Q
    shared = basis[:, :2] @ torch.tensor([1., .5])
    directions = torch.randn(8, D-2, generator=g)
    directions = F.normalize(directions, dim=-1) @ basis[:, 2:].T
    targets = shared[None, :] + .8 * directions
    # 32 sequential draws with recurring domains and new arrivals.
    schedule = [0, 0, 1, 0, 2, 1, 0, 3, 0, 2, 4, 0, 1, 5, 0, 2,
                6, 0, 1, 3, 7, 0, 2, 1, 4, 0, 3, 5, 0, 1, 6, 0]
    values = torch.randn(FACTS, generator=g)
    ranks = torch.arange(1, FACTS+1).float()
    probs = []
    for domain in range(8):
        p = ranks.pow(-1.35).roll(domain*7)
        probs.append(p/p.sum())
    return targets, schedule, values, torch.stack(probs)


def batch(seed, task, step, domain, targets, values, probs, n):
    g = gen(seed*1000000 + task*1000 + step)
    x = torch.randn(n, D, generator=g)
    y = x @ targets[domain] + .02*torch.randn(n, generator=g)
    ids = torch.multinomial(probs[domain], n, replacement=True, generator=g)
    return x, y, ids, values[ids]


class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.basis = nn.Parameter(torch.eye(D))
        self.heads = nn.ParameterList([nn.Parameter(torch.zeros(MAX_RANK)) for _ in range(TASKS)])
        self.register_buffer("rank", torch.tensor(2))
        self.register_buffer("rebuild_channels", torch.tensor(0))
        self.register_buffer("fact_values", torch.zeros(FACTS))
        self.register_buffer("fact_present", torch.zeros(FACTS, dtype=torch.bool))
        self.register_buffer("counts", torch.zeros(FACTS))

    def forward(self, x, task):
        r = int(self.rank)
        return (x @ self.basis[:, :r]) @ self.heads[task][:r]

    @torch.no_grad()
    def expand(self, x, residual, new_rank):
        r = int(self.rank)
        u, transform = torch.linalg.qr(self.basis[:, :r], mode="reduced")
        for head in self.heads:
            head[:r].copy_(transform @ head[:r].clone())
        grad = x.T @ residual / len(x)
        candidates = torch.cat([grad[:, None], torch.eye(D, device=x.device)], 1)
        for v in candidates.T:
            v = v - u @ (u.T @ v)
            norm = v.norm()
            if norm > 1e-6 and u.shape[1] < new_rank:
                u = torch.cat([u, (v/norm)[:, None]], 1)
        self.basis[:, :new_rank].copy_(u[:, :new_rank])
        self.rank.fill_(new_rank)


@torch.no_grad()
def allocate_facts(model, ids, vals, arm):
    model.counts.scatter_add_(0, ids, torch.ones_like(vals))
    r = int(model.rank)
    slots = min(FACTS, max(0, (BUDGET-r*RANK_BITS)//FACT_BITS))
    if arm == "uniform":
        # Fixed key order independent of observed frequency.
        order = torch.arange(FACTS, device=ids.device)
    else:
        order = model.counts.argsort(descending=True, stable=True)
    keep = torch.zeros_like(model.fact_present)
    keep[order[:slots]] = True
    added = int((keep & ~model.fact_present).sum())
    model.fact_values[~keep] = 0
    model.fact_present.copy_(keep)
    for key in ids.unique():
        if keep[key]:
            model.fact_values[key] = vals[ids == key].mean()
    return added


def run(block, arm, seed, steps, device, scale, log):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    targets, schedule, values, probs = world(seed)
    model = Shared().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.025, weight_decay=0.)
    # Recoverable replay is generated from fixed seeds rather than stored tensors.
    tasks = min(TASKS, steps)
    def predict(prompts):
        with torch.no_grad():
            x = torch.ones(len(prompts), D, device=device)
            return model(x, 0).tolist()
    log.bind(model, predict)
    start = log.restore(model, opt)
    for t in range(start, steps):
        task = min(tasks-1, t*tasks//steps)
        prev_task = min(tasks-1, (t-1)*tasks//steps) if t else -1
        domain = schedule[task]
        x, y, ids, fv = batch(seed, task, t, domain, targets, values, probs, 16)
        x, y, ids, fv = (v.to(device) for v in (x,y,ids,fv))
        if task != prev_task:
            with torch.no_grad():
                residual = y - model(x, task)
                u = torch.linalg.qr(model.basis[:, :int(model.rank)], mode="reduced").Q
                grad = x.T @ residual / len(x)
                ratio = float((grad-u@(u.T@grad)).square().sum() / grad.square().sum().clamp_min(1e-12))
                r = int(model.rank)
                if arm == "fixed":
                    nr = r
                elif arm == "no_shift" or ratio > .25:
                    if arm == "double":
                        nr = r*2
                    elif arm == "additive":
                        nr = r+1
                    elif arm == "facts_first":
                        # Reserve room for all fact keys before expanding.
                        nr = min(r+1, (BUDGET-FACTS*FACT_BITS)//RANK_BITS)
                    else:
                        nr = math.ceil(1.4*r)
                else:
                    nr = r
                nr = min(MAX_RANK, BUDGET//RANK_BITS, nr)
                if arm == "pareto" and nr > r:
                    # Compare marginal squared-error reduction per bit with
                    # the empirical frequency value of displaced facts.
                    counts = model.counts + torch.bincount(ids, minlength=FACTS)
                    ordered = counts.sort(descending=True).values
                    while nr > r:
                        old_slots = min(FACTS, max(0, (BUDGET-r*RANK_BITS)//FACT_BITS))
                        new_slots = min(FACTS, max(0, (BUDGET-nr*RANK_BITS)//FACT_BITS))
                        lost = float(ordered[new_slots:old_slots].sum() / counts.sum().clamp_min(1))
                        gain = float(grad.square().sum() * ratio)
                        if gain >= .05 * lost:
                            break
                        nr -= 1
                if nr > r:
                    model.expand(x, residual, nr)
                    # QR changes coordinates of the heads and basis.
                    # Discard their old Adam moments after the change.
                    opt.state.clear()
                    model.rebuild_channels.add_(nr)
        allocate_facts(model, ids, fv, arm)
        # All arms consume 16 examples per optimizer update. Replay replaces
        # half the current examples after the first task.
        if task > 0 and arm != "no_replay":
            old = (t*7+seed) % task
            ox, oy, _, _ = batch(seed, old, old*13, schedule[old], targets, values, probs, 8)
            loss = .5*F.mse_loss(model(x[:8], task), y[:8])
            loss = loss + .5*F.mse_loss(model(ox.to(device), old), oy.to(device))
        else:
            loss = F.mse_loss(model(x, task), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if t%64 == 0 or t+1 == steps:
            log(t+1, loss=float(loss.detach()), rank=int(model.rank))
        log.checkpoint(t+1, model, opt)
    cases = []
    with torch.no_grad():
        for task in range(tasks):
            x,y,ids,fv = batch(seed+999, task, 999, schedule[task], targets, values, probs, 64)
            x,y,ids,fv = (v.to(device) for v in (x,y,ids,fv))
            pred = model(x, task)
            fpr = model.fact_values[ids] * model.fact_present[ids]
            # Binary tolerance is fixed before training.
            for k in range(len(x)):
                ok = bool(abs(float(pred[k]-y[k])) < .25)
                cases.append(dict(id=f"task{task}-example{k}", estimate=float(pred[k]),expected=float(y[k]),prediction=int(ok),
                                  target=1, score=int(ok), domain=schedule[task],
                                  operator_error=float((pred[k]-y[k]).square()),
                                  fact_error=float((fpr[k]-fv[k]).square())))
        r = int(model.rank)
        fact_n = int(model.fact_present.sum())
        active_bits = r*RANK_BITS + fact_n*FACT_BITS + FACTS*32
        metrics = {"primary": sum(c["score"] for c in cases)/len(cases),
                   "operator_mse": sum(c["operator_error"] for c in cases)/len(cases),
                   "fact_mse": sum(c["fact_error"] for c in cases)/len(cases),
                   "active_rank": r, "fact_slots": fact_n, "active_bits": active_bits,
                   "budget_bits_excluding_frequency_metadata": BUDGET,
                   "frequency_metadata_bits": FACTS*32,
                   "rebuild_channels": int(model.rebuild_channels),
                   "rebuild_bits": int(model.rebuild_channels)*RANK_BITS,
                   "tasks": tasks, "limits": "Synthetic linear tasks; task IDs supplied. Replay examples regenerated from seeds. "
                   "Active bits price reserved task coefficients, shared basis, fact keys and values; "
                   "optimizer state and replay computation excluded."}
    return metrics, cases, model.state_dict()
