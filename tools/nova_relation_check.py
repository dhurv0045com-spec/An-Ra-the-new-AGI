"""Replay the two archived diagnostic problems with unchanged IVIL thresholds."""

import gc
import math
import sys
from pathlib import Path

import torch

from gauntlet.ivil import IVIL_PROBE_SPECS, execute_ivil_probe
from janus_nova_two.archive import SOURCE, Campaign, check
from janus_nova_two.gauntlet_wiring import build_ivil_subject, weight_digest
from tools.nova12_audit import Bridge, guard, save


def main(root):
    torch.set_num_threads(1)
    c = Campaign()
    for key in ["nova1_s20_s7", "nova2_s100_s7"]:
        print(key, guard())
        m = c.load(key, "cuda:0")
        initial = weight_digest(m)
        sub = build_ivil_subject(
            m, subject_id=key, display_name=key, source_commit=SOURCE, seed=9917
        )
        report = Bridge.run_ivil_stage0_kill_gate(
            sub, require_causal_mask=True, fail_fast=False
        )
        print("diagnostic only", report["kill_reasons"])
        save(root / (key + "_gate.json"), report)
        result = {}
        for spec, fn in IVIL_PROBE_SPECS:
            if spec.probe_id in ("IVIL-ALG07", "IVIL-ALG06"):
                d = execute_ivil_probe(spec, fn, sub).to_dict()
                print(spec.probe_id, d["status"], d["submetrics"])
                result[spec.probe_id] = d
        check(
            math.isfinite(result["IVIL-ALG07"]["submetrics"]["magnitude_ratio"]),
            "nonfinite",
        )
        check(initial == weight_digest(m), "mutated weights")
        result["gpu"] = guard()
        save(root / (key + "_diagnosis.json"), result)
        del sub, m
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
