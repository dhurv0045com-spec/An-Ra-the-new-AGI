"""Exact all-start scoring under three forms of long composition."""

import torch, json, sys
from pathlib import Path
from rollout_probe import fit, TABLE


def project(b):
    # Maximum likelihood one-to-one assignment on the four states.
    from itertools import permutations

    choices = torch.tensor(list(permutations(range(4))))
    labels = b.log()[:, :, torch.arange(4), choices].sum(-1).argmax(-1)
    return torch.nn.functional.one_hot(choices[labels], 4).float()


def run(b, s, length, kind):
    n = 256
    g = torch.Generator().manual_seed(s * 10000 + length)
    d = torch.arange(n) % 4
    code = torch.randint(2, (n, length), generator=g)
    if kind == "repeat":
        code = code[:, :4].repeat(1, length // 4)
    if kind == "mirror":
        code = torch.cat([code[:, : length // 2], code[:, : length // 2].flip(1)], 1)
    if kind == "collapse":
        code[:, length // 2] = 2
    # Mirroring symbols is not necessarily an inverse for a 3-cycle.
    target = torch.arange(4).expand(n, 4)
    mats = b[d[:, None], (code + d[:, None]) % 3]
    for op in code.T:
        target = TABLE[op[:, None], target]
    if kind != "collapse":
        assert (target.sort(1).values == torch.arange(4)).all()
    stats = {}
    for name, bank in [
        ("project", project(b)[d[:, None], (code + d[:, None]) % 3]),
        ("project_wrong", project(b)[d[:, None], (code + d[:, None] + 1) % 3]),
        ("soft", mats),
        ("double", mats.double()),
        ("sharp", mats.double().pow(4)),
        ("hard", torch.nn.functional.one_hot(mats.argmax(-1), 4).float()),
        ("wrong", b[d[:, None], (code + d[:, None] + 1) % 3]),
    ]:
        if name == "sharp":
            bank = bank / bank.sum(-1, keepdim=True)
        p = torch.eye(4, dtype=bank.dtype).expand(n, 4, 4)
        for a in bank.unbind(1):
            p = torch.bmm(p, a)
        pred = p.argmax(-1)
        ok = pred == target
        stats[name] = dict(
            correct=int(ok.sum()),
            families=int(ok.all(1).sum()),
            constant=int((pred == pred[:, :1]).all(1).sum()),
        )
    return stats


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (401, 409, 419, 421, 431, 433, 439, 443):
        for mode in ("terminal", "step1", "random"):
            b = fit(seed, mode)
            for length in (16, 64, 128):
                for kind in ("independent", "repeat", "mirror", "collapse"):
                    rows.append(
                        dict(
                            seed=seed,
                            mode=mode,
                            length=length,
                            kind=kind,
                            stats=run(b, seed, length, kind),
                        )
                    )
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
