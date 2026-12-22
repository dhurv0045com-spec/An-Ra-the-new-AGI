from neural_stream import trial, setup
import torch, sys, json
from pathlib import Path

if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (1201, 1213, 1217, 1223, 1229, 1231, 1237, 1249):
        net, sense = setup(seed)
        for regime in ("separated", "drift", "ambiguous"):
            for noise in (0.0, 0.1):
                for packed, policy in (
                    (False, "protected"),
                    (True, "protected"),
                    (True, "nearest"),
                    (True, "private"),
                ):
                    rows.append(trial(seed, net, sense, policy, regime, noise, packed))
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
