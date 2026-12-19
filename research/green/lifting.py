"""Learn noisy operator lifting from paired synthetic domains."""
import itertools
import math
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("learned", "ridge", "transpose", "no_label", "no_whiten", "no_snap", "clean_train", "source_only")
D, A = 4, 12


def _generator(seed):
    return torch.Generator().manual_seed(int(seed) % (2**63-1))


def _orth(n, k, g):
    return torch.linalg.qr(torch.randn(n, k, generator=g)).Q


def _domain(seed, condition):
    g = _generator(seed)
    u, v = _orth(A, D, g), _orth(D, D, g)
    e = u @ torch.diag(torch.logspace(0, math.log10(condition), D)) @ v.T
    z = torch.randn(D, 96, generator=g)
    x = e @ z + .005 * torch.randn(A, 96, generator=g)
    # Estimate the encoder from independent labeled calibration probes.
    est = x @ torch.linalg.pinv(z)
    # The unlabeled arm sees the covariance subspace, without z.
    basis = torch.linalg.svd(x, full_matrices=False).U[:, :D]
    return e, est, basis


def _family():
    perms = list(itertools.permutations(range(D)))
    cycles = []
    for p in perms:
        j, seen = 0, set()
        while j not in seen:
            seen.add(j)
            j = p[j]
        if len(seen) == D:
            cycles.append(p)
    swaps = []
    for i in range(D):
        for j in range(i+1, D):
            p = list(range(D))
            p[i], p[j] = p[j], p[i]
            swaps.append(tuple(p))
    singular = [p for p in itertools.product(range(D), repeat=D)
                if len(set(p)) == 2]
    eye = torch.eye(D)
    triples = list(itertools.product(cycles, swaps, singular))
    # Disjoint source/target triples; a fixed shuffle removes ordering bias.
    order = torch.randperm(len(triples), generator=_generator(9817)).tolist()
    return torch.stack([torch.stack([eye[:, list(p)] for p in triples[i]]) for i in order])


FAMILY = _family()


def _observations(ops, domain, sigma, g, mode):
    e, est, basis = domain
    n = len(ops)
    a = torch.stack((ops[:, 0] @ ops[:, 0],
                     ops[:, 0] @ ops[:, 0] @ ops[:, 0],
                     ops[:, 0] @ ops[:, 1],
                     ops[:, 0] @ ops[:, 2]), dim=1)
    q = e @ a @ torch.linalg.pinv(e)
    q = q + sigma * torch.randn(n, 4, A, A, generator=g)
    if mode == "transpose":
        # SC-17: lift in ambient coordinates with a transpose, then
        # project the result for canonical readout.
        g = q[:, 1] @ q[:, 0].transpose(-1, -2)
        cand = torch.stack((g, g.transpose(-1, -2) @ q[:, 2],
                            g.transpose(-1, -2) @ q[:, 3]), 1)
        return torch.linalg.pinv(est) @ cand @ est
    if mode == "no_label":
        return basis.T @ q @ basis
    if mode == "no_whiten":
        return est.T @ q @ est
    return torch.linalg.pinv(est) @ q @ est


def _candidate(q, transpose=False):
    if transpose:
        return q
    q2, q3, qgh, qgt = q.unbind(1)
    eye = torch.eye(D, device=q.device)
    g = q3 @ torch.linalg.solve(q2.transpose(-1, -2) @ q2 + .001 * eye,
                                q2.transpose(-1, -2))
    # The general inverse also works in an unknown orthonormal subspace.
    gi = torch.linalg.solve(g.transpose(-1, -2) @ g + .001 * eye,
                            g.transpose(-1, -2))
    return torch.stack((g, gi @ qgh, gi @ qgt), 1)


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3*D*D, 64), nn.GELU(),
                                 nn.Linear(64, 3*D*D))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.log_scale = nn.Parameter(torch.tensor(1.4))

    def forward(self, q, arm):
        c = _candidate(q, transpose=arm == "transpose")
        logits = c * self.log_scale.exp().clamp(max=30)
        if arm not in ("ridge", "transpose"):
            logits = logits + self.net(c.flatten(1)).reshape_as(c)
        return logits


def _train_loss(model, q, ops, arm):
    logits = model(q, arm)
    if arm == "no_label":
        # Self-supervise by reconstructing the four observed products in the
        # unlabeled subspace. No canonical operator targets are accessed here.
        g, h, t = logits.unbind(1)
        reconstructed = torch.stack((g@g, g@g@g, g@h, g@t), 1)
        return F.mse_loss(reconstructed, q) + .1 * F.mse_loss(
            logits, _candidate(q).detach())
    # Each column is a categorical destination.
    loss = F.cross_entropy(logits.transpose(-1, -2).reshape(-1, D),
                           ops.argmax(-2).reshape(-1))
    return loss


def _inferred(model, q, arm):
    logits = model(q, arm)
    if arm == "no_label":
        return logits
    if arm == "no_snap":
        return logits.softmax(dim=-2)
    return F.one_hot(logits.argmax(-2), D).transpose(-1, -2).float()


def _identifiability():
    eye = torch.eye(D)
    jordan = eye.clone()
    jordan[0, 1] = 1
    collision = all(torch.equal(torch.trace(torch.linalg.matrix_power(eye, k)),
                                torch.trace(torch.linalg.matrix_power(jordan, k)))
                    for k in range(1, D+1))
    cycle = torch.eye(D)[:, [1, 2, 3, 0]]
    centralizer = sum(torch.equal(cycle @ torch.eye(D)[:, list(p)],
                                  torch.eye(D)[:, list(p)] @ cycle)
                      for p in itertools.permutations(range(D)))
    assert collision and not torch.equal(eye, jordan) and centralizer == D
    return {"trace_collision_distinct_jordan": collision,
            "cycle_permutation_centralizer": int(centralizer)}


def run(block, arm, seed, steps, device, scale, log):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    model = Denoiser().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    source = [_domain(seed*1000 + i, c) for i, c in enumerate((1., 3., 6., 10.))]
    split = int(len(FAMILY)*.8)
    def predict(prompts):
        # Checkpoint binding uses a deterministic diagnostic input.
        import hashlib
        indices=[int(hashlib.sha256(str(p).encode()).hexdigest()[:8],16)%split for p in prompts]
        q = _observations(FAMILY[indices], source[0], 0.,_generator(12), arm).to(device)
        with torch.no_grad():
            return model(q, arm)[:, 0, :, 0].argmax(-1).float().tolist()
    log.bind(model, predict)
    start = log.restore(model, opt)
    for t in range(start, steps):
        g = _generator(seed*100000 + t)
        idx = torch.randint(split, (16,), generator=g)
        ops = FAMILY[idx]
        domain = source[t % len(source)]
        sigma = 0. if arm == "clean_train" else (0., .005, .03)[t % 3]
        q = _observations(ops, domain, sigma, g, arm).to(device)
        loss = _train_loss(model, q, ops.to(device), arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if t % 64 == 0 or t+1 == steps:
            log(t+1, loss=loss.item())
        log.checkpoint(t+1, model, opt)
    model.eval()
    cases = []
    with torch.no_grad():
        for ci, condition in enumerate((1., 6., 12.)):
            domain = _domain(seed*1000 + 100 + ci, condition)
            # source_only deliberately reuses its source calibration map.
            for ni, sigma in enumerate((0., .005, .03, .15)):
                g = _generator(seed*100000 + 90000 + ci*100 + ni)
                count = 8 if steps <= 4 else 64
                idx = torch.randint(split, len(FAMILY), (count,), generator=g)
                ops = FAMILY[idx]
                if arm == "source_only":
                    # Reproject ambient observations with source calibration.
                    q = _observations_source_only(ops, domain, source[0], sigma, g)
                else:
                    q = _observations(ops, domain, sigma, g, arm)
                inferred = _inferred(model, q.to(device), arm).cpu()
                if arm == "no_label":
                    e, _, u = domain
                    change = u.T @ e
                    # Canonical labels are used only by the evaluator.
                    inferred = torch.linalg.pinv(change) @ inferred @ change
                for length in (8, 16, 32, 64):
                    symbols = torch.randint(3, (count, length), generator=g)
                    starts = torch.randint(D, (count,), generator=g)
                    edited = symbols.clone()
                    edited[:, -1] = (edited[:, -1]+1) % 3
                    both = torch.stack((symbols, edited), 1).reshape(count*2, length)
                    initial = starts.repeat_interleave(2)
                    truth = initial.clone()
                    state = F.one_hot(initial, D).float()
                    for j in range(length):
                        sym = both[:, j]
                        pair = torch.arange(count).repeat_interleave(2)
                        truth = ops[pair, sym, :, truth].argmax(-1)
                        state = (inferred[pair, sym] @ state.unsqueeze(-1)).squeeze(-1)
                        state = state / state.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    pred = state.argmax(-1).reshape(count, 2)
                    target = truth.reshape(count, 2)
                    for k in range(count):
                        p, y = pred[k].tolist(), target[k].tolist()
                        cases.append(dict(id=f"c{ci}-n{ni}-l{length}-{k}", prediction=p,
                                          target=y, score=int(p == y),
                                          condition=condition, noise=sigma, length=length, triple=int(idx[k]), start=int(starts[k]),symbols=symbols[k].tolist()))
    metrics = {"primary": sum(c["score"] for c in cases)/len(cases),
               "identifiability": _identifiability(),
               "source_triples": split, "heldout_triples": len(FAMILY)-split,
               "limits": "Synthetic one-hot operators; labeled state probes except no_label. "
                         "No-label evaluation uses an oracle coordinate readout."}
    return metrics, cases, model.state_dict()


def _observations_source_only(ops, domain, source, sigma, g):
    e, _, _ = domain
    _, est, _ = source
    n = len(ops)
    a = torch.stack((ops[:, 0]@ops[:, 0], ops[:, 0]@ops[:, 0]@ops[:, 0],
                     ops[:, 0]@ops[:, 1], ops[:, 0]@ops[:, 2]), 1)
    q = e @ a @ torch.linalg.pinv(e) + sigma*torch.randn(n, 4, A, A, generator=g)
    return torch.linalg.pinv(est) @ q @ est
