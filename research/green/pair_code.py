"""Compare a nearly parameter-matched pair-code dictionary with factorized inputs."""

from pathlib import Path
import sys, json, torch
from rollout_probe import fit, TABLE
from all_starts import run

if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (503, 509, 521, 523, 541, 547, 557, 563):
        for paired in (False, True):
            for mode in ("terminal", "step1"):
                b = fit(seed, mode, paired)
                for L in (16, 64, 128):
                    for kind in ("independent", "collapse"):
                        rows.append(
                            dict(
                                seed=seed,
                                mode=mode,
                                paired=paired,
                                length=L,
                                kind=kind,
                                transition_correct=[
                                    int(
                                        (
                                            b[d, (torch.arange(3) + d) % 3].argmax(-1)
                                            == TABLE
                                        ).sum()
                                    )
                                    for d in range(4)
                                ],
                                stats=run(b, seed, L, kind),
                            )
                        )
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
