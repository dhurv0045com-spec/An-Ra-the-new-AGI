"""Disposable CPU lifecycle fixture. Runs one update, evaluates and verifies its archive."""

import json
import tempfile
import time
from pathlib import Path
import torch
from .custody import locate
from .design import Job, bind
from .worker import run_job
from .release import publish, verify_volume
from .evaluation import evaluate_panel
from .models import build_x7_model
from .analysis import rescore


def check():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        spec, key = bind(
            Job("S2", "smoke", 7, scale="tiny", updates=1), "pure-ce", "fixture"
        )
        if (
            run_job(spec, "smoke", root, [], "cpu", time.time() + 180, smoke=True)
            != "COMPLETE"
        ):
            raise ValueError("Fixture did not execute")
        ck = locate([root], "smoke", key)
        state = torch.load(ck, map_location="cpu", weights_only=True)
        m = build_x7_model(spec["arch"], "tiny", seed=7)
        m.load_state_dict(state["model"])
        # Reserved fixture namespace, independent of sealed research parents.
        for split in ("dev", "confirm", "ood_transfer"):
            p = evaluate_panel(m, split, 17, 1, families=("X01",), device="cpu")
            rescore(p)
        n = publish(root)
        verify_volume(root)
        return dict(
            files=n,
            successful_updates=state["state"]["successful"],
            replayed_fixture_panels=3,
        )


if __name__ == "__main__":
    print(json.dumps(check()))
