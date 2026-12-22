"""Independent erase, reversibility, shear and noise factors for the next Kernel study."""

import itertools, json, sys
from pathlib import Path
import torch
from kernel import TABLE, KEYS


def panel(seed, length, domain, n=64):
    g = torch.Generator().manual_seed(seed)

    def draw(k, *shape):
        return torch.randint(k, shape, generator=g)

    q = draw(KEYS, n)
    other = (q + draw(KEYS - 1, n) + 1) % KEYS
    keys = torch.stack([q, other, q, other], 1)
    start = draw(4, n)
    initial = (start + 1 + draw(3, n)) % 4
    distractor = draw(4, n)
    hidden = draw(4, n)
    eps = torch.randn(n, 5, 12, generator=g)
    cost = torch.tensor([0.02, 0.30, 0.75, 1.05])[draw(4, n)]
    ops = draw(2, n, length)
    position = draw(length, n)
    for erased, rev, shear, noise in itertools.product(
        (False, True), (False, True), (1, 10), (0.0, 0.025)
    ):
        code = ops.clone()
        if not rev:
            code[torch.arange(n), position] = 2
        y = start.clone()
        trace = []
        for op in code.T:
            y = TABLE[op, y]
            trace.append(y)
        tomb = torch.full_like(q, 4)
        binding = tomb if erased else start
        # Use the same latent start in both views. Only erased views need the observation.
        symbols = torch.stack(
            [initial, distractor, binding, tomb, start if erased else hidden], 1
        )
        transform = torch.eye(5)
        transform[1, 0] = (shear - 1) / shear**0.5
        raw = (
            torch.nn.functional.pad(torch.eye(5)[symbols] @ transform, (0, 7))
            + noise * eps
        )
        x = dict(
            raw=raw,
            decoded=raw[:, :, :5] @ torch.linalg.inv(transform),
            keys=keys,
            query=q,
            extra=other,
            domain=torch.full_like(q, domain),
            program=(code + domain) % 3,
            cost=cost,
        )
        targets = dict(
            binding=binding, target=y, start=start, trace=torch.stack(trace, 1)
        )
        yield (erased, rev, shear, noise), x, targets


def build():
    jobs = []
    for seed, scale, loss, readout in itertools.product(
        (211, 223, 227, 229, 233, 239),
        ("compact", "S20", "S50"),
        ("terminal", "first_step", "random_step", "first_error"),
        ("joint", "fixed"),
    ):
        jobs.append(
            dict(
                seed=seed,
                scale=scale,
                loss=loss,
                arm=readout,
                updates=1024,
                job_id=f"{scale}-{loss}-{readout}-{seed}",
                stage="screen" if scale == "compact" else "conditional",
            )
        )
    assert len({j["job_id"] for j in jobs}) == 144
    return dict(
        status="proposed_only",
        jobs=jobs,
        eval_lengths=[2, 8, 16, 32, 64, 128],
        cells=16,
        domains=4,
        rows_per_cell=64,
    )


if __name__ == "__main__":
    from kernel import Kernel

    torch.set_num_threads(1)
    torch.manual_seed(211)
    m = Kernel("compact", False).eval()
    count = 0
    with torch.no_grad():
        for L, d in itertools.product(build()["eval_lengths"], range(4)):
            seen = {}
            for (erase, rev, k, s), x, t in panel(1000000 + 100 * d + L, L, d):
                assert "target" not in x and "trace" not in x and "binding" not in x
                assert torch.equal(t["target"], seen.setdefault(rev, t["target"]))
                assert ((x["program"] - d) % 3 == 2).any(1).eq(not rev).all()
                assert t["binding"].eq(4).eq(erase).all()
                assert torch.isfinite(m(x, "joint")[0]).all()
                count += len(t["target"])
    assert count == 24576
    print("panel compatibility passed", count)
    Path(sys.argv[1]).write_text(json.dumps(build(), indent=1) + "\n")
