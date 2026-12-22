from adaptive_trials import trial
from itertools import product
from pathlib import Path
import sys, json

rows = []
for seed in (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049):
    for maps, rev, policy, threshold in product(
        (False, True), (False, True), ("adaptive", "random"), (0.98, 0.999)
    ):
        row = trial(seed, maps, rev, 0.10, 16, policy, threshold)
        row["threshold"] = threshold
        rows.append(row)
    print(seed, flush=True)
Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
