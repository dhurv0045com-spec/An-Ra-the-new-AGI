"""Learn a finite operator dictionary and separate local from accumulated errors."""

import sys, json
from pathlib import Path
import torch
import torch.nn.functional as F
from kernel import TABLE


def panel(seed, n, length, reversible):
    g = torch.Generator().manual_seed(seed)
    d = torch.randint(4, (n,), generator=g)
    ops = torch.randint(2 if reversible else 3, (n, length), generator=g)
    if not reversible:
        ops[torch.arange(n), torch.randint(length, (n,), generator=g)] = 2
    y = [torch.randint(4, (n,), generator=g)]
    for op in ops.T:
        y.append(TABLE[op, y[-1]])
    return d, (ops + d[:, None]) % 3, torch.stack(y, 1)


def fit(seed, mode, paired=False, holdout=False):
    torch.manual_seed(seed)
    # Low rank shared embedding for domain and symbol, nonlinear dictionary.
    model = torch.nn.Sequential(
        torch.nn.Linear(12 if paired else 7, 10 if paired else 12),
        torch.nn.Tanh(),
        torch.nn.Linear(10 if paired else 12, 16),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.015)
    features = torch.cat(
        (torch.eye(4).repeat_interleave(3, 0), torch.eye(3).repeat(4, 1)), 1
    )

    if paired:
        features = torch.eye(12)

    def bank():
        return model(features).view(4, 3, 4, 4).softmax(-1)

    for t in range(160):
        L = (2, 4, 8)[t % 3]
        d, o, y = panel(seed * 10000 + t, 32, L, t % 2 == 0)
        if holdout:
            # Withhold only (domain 3, symbol 0). Fill those rows from domain 0
            # which has the same operator coding. All 32 labels remain valid.
            d = torch.where((d == 3) & (o == 0).any(1), 0, d)
            assert not ((d == 3) & (o == 0).any(1)).any()
            if paired == "shared":
                d = d % 3
        p = F.one_hot(y[:, 0], 4).float()
        a = bank()[d[:, None], o]
        trace = []
        for m in a.unbind(1):
            p = torch.bmm(p[:, None], m).squeeze(1)
            trace.append(p)
        states = torch.stack(trace, 1)
        loss = F.nll_loss(p.clamp_min(1e-12).log(), y[:, -1])
        if mode != "terminal":
            if mode == "first":
                wrong = states.detach().argmax(-1) != y[:, 1:]
                i = torch.where(wrong.any(1), wrong.long().argmax(1), L - 1)
            elif mode == "random":
                i = torch.randint(
                    L, (32,), generator=torch.Generator().manual_seed(seed * 100000 + t)
                )
            else:
                i = torch.zeros(32, dtype=torch.long)
            idx = torch.arange(32)
            loss = loss + F.nll_loss(
                states[idx, i].clamp_min(1e-12).log(), y[idx, i + 1]
            )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return bank().detach()


def evaluate(b, seed, L, rev):
    d, o, y = panel(9000000 + seed * 1000 + L + 100 * rev, 512, L, rev)
    a = b[d[:, None], o]
    ix = torch.arange(len(d))
    z = y[:, 0]
    wrong = (z + 1) % 4
    alternate = wrong.clone()
    p = F.one_hot(z, 4).float()
    intact = torch.ones_like(z, dtype=torch.bool)
    local = []
    for t, m in enumerate(a.unbind(1)):
        p = torch.bmm(p[:, None], m).squeeze(1)
        local.append(m[ix, y[:, t]].argmax(1) == y[:, t + 1])
        z = m[ix, z].argmax(1)
        wrong = m[ix, wrong].argmax(1)
        alternate = TABLE[(o[:, t] - d) % 3, alternate]
        intact = intact & (z == y[:, t + 1])
    return {
        k: int(v.sum())
        for k, v in dict(
            soft=p.argmax(1) == y[:, -1],
            hard=z == y[:, -1],
            survival=intact,
            wrong_key=wrong == y[:, -1],
            changed=alternate != y[:, -1],
            changed_joint=(alternate != y[:, -1])
            & (wrong == alternate)
            & (z == y[:, -1]),
            local=torch.stack(local),
        ).items()
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for s in (113, 127, 139, 151, 163, 179):
        for mode in ("terminal", "first", "random", "step1"):
            b = fit(s, mode)
            for L in (2, 8, 16, 32, 64, 128):
                for rev in (False, True):
                    rows.append(
                        dict(
                            seed=s,
                            mode=mode,
                            length=L,
                            reversible=rev,
                            n=512,
                            **evaluate(b, s, L, rev),
                        )
                    )
        print(s, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
