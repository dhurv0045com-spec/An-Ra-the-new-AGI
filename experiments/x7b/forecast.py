"""Compute planning scenarios from X7 receipts. These estimates are not admission gates."""
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from .design import crosswalk, registry


def estimate():
    audit = json.loads(Path("Experiment Result/V8-X7B/TIME_AUDIT.json").read_text())
    rates = [r["iteration_seconds"]/1024 for wave in audit["waves"] for r in wave["jobs"] if "iteration_seconds" in r]
    rows = crosswalk()
    reused = {r["x7b_job_id"] for r in rows if r["disposition"]=="VERIFIED_REUSABLE"}
    remaining = [j for j in registry() if j.id not in reused]
    output = {}
    for label, rate, occupancy in (("fast",min(rates),.90),("central",median(rates),.80),("slow",max(rates),.65)):
        hours = 0
        for j in remaining:
            factor = 2.5 if j.scale=="S50" else 1.
            updates = j.updates - (917 if j.original_job_ids==("S2_grammar-ce-v2_S20_7",) else 0)
            # Residual includes dev + startup. Six ladder cells cost unknown; allocate one residual.
            hours += factor*(updates*rate+audit["completed_residual_seconds"]/9)/3600
        sealed = sum(j.stage in ("S5","S5Q","S7") for j in remaining)
        extra = sealed * (audit["completed_residual_seconds"]/9) * 2 / 3600
        output[label] = dict(training_and_dev_lane_hours=round(hours,1),confirmation_allowance_lane_hours=round(extra,1),
                             five_hour_sessions=ceil((hours+extra)/(2*(280/60)*occupancy)))
    return dict(stages=dict(Counter(j.stage for j in registry())),sessions_all_gates_eligible=output,
                assumptions="Historic S20 iteration rate, S50 time multiplier 2.5, 20 min reserve, 65-90% usable lane occupancy; confirmation costs two historical residuals per selected job. Unmeasured on X7B.",
                checkpoint_GiB_one_per_remaining_fit=round(sum(audit["median_s20_checkpoint_bytes"]*(2.5 if j.scale=="S50" else 1) for j in remaining if j.updates)/2**30,1))


if __name__=="__main__":
    print(json.dumps(estimate(),indent=2))
