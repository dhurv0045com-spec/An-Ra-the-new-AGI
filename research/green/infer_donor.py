"""Infer a donor from visible transitions, then test the unidentifiable alternative."""

from pathlib import Path
import torch, sys, json
from rollout_probe import fit, TABLE

torch.set_num_threads(1)
rows = []
for seed in (701, 709, 719, 727, 733, 739, 743, 751):
    b = fit(seed, "step1", True, holdout=True)
    dist = (b[:3, 1:] - b[3, 1:]).square().sum((1, 2, 3))
    donor = int(dist.argmin())
    ops = torch.randint(2, (256, 64), generator=torch.Generator().manual_seed(seed))
    ops[:, 0] = 0
    for kind, source in [("raw", 3), ("nearest", donor), ("next", (donor + 1) % 3)]:
        bank = b[3].argmax(-1).clone()
        bank[0] = b[source, 0].argmax(-1)
        for conflict in (False, True):
            truth = TABLE.clone()
            if conflict:
                truth[0] = torch.tensor([0, 1, 3, 2])
            target = torch.arange(4).expand(256, 4)
            pred = target.clone()
            for op in ops.T:
                target = truth[op[:, None], target]
                pred = bank[op[:, None], pred]
            rows.append(
                dict(
                    seed=seed,
                    kind=kind,
                    conflict=conflict,
                    chosen=source,
                    dist=dist.tolist(),
                    held=int((bank[0] == truth[0]).sum()),
                    families=int((pred == target).all(1).sum()),
                )
            )
    print(seed, flush=True)
Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
