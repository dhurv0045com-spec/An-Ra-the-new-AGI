"""Probe one unseen dictionary entry and an explicitly supplied equivalence."""

import sys, json, torch
from pathlib import Path
from rollout_probe import fit, TABLE

if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (601, 607, 613, 617, 619, 631, 641, 643):
        for kind, paired in [("factor", False), ("pair", True), ("shared", "shared")]:
            b = fit(seed, "step1", paired, holdout=True)
            bank = b[0 if paired == "shared" else 3]
            local = bank.argmax(-1) == TABLE
            ops = torch.randint(
                2, (256, 64), generator=torch.Generator().manual_seed(seed)
            )
            ops[:, 0] = 0
            state = torch.arange(4).expand(256, 4)
            pred = state.clone()
            for op in ops.T:
                state = TABLE[op[:, None], state]
                pred = bank.argmax(-1)[op[:, None], pred]
            rows.append(
                dict(
                    seed=seed,
                    kind=kind,
                    held=int(local[0].sum()),
                    seen=int(local[1:].sum()),
                    families=int((pred == state).all(1).sum()),
                )
            )
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
