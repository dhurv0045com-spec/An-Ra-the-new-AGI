"""Public follow-up on disjoint priors. No selection on these outputs."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import torch
from anra_v5.palantiri import write_json_safe
from experiments.v9.audit import REPAIR, decision, training
from experiments.v9.frozen import verify_archive, PRIORS, checkpoint
from experiments.v9.saturation import saturate
from experiments.x9.models import build_x9_model
from gauntlet.contracts import canonical_sha256
from tools.a13_inference_repair import _model_param_sha256, _score_4cand_logprob

UNSEEN = (61, 64, 72, 78, 81, 83, 86, 87, 89, 92, 93, 95)
PRICES = (4, 104, 96, 196, 94, 95)


def design():
    seen = set(PRIORS)
    for name in ("A13_COUNTERFACTUAL/LOCKED_PANEL_AND_PROTOCOL.json",
                 "A13_INFERENCE_REPAIR/LOCKED_CONFIRM_96_PROTOCOL.json"):
        for c in json.loads((REPAIR.parent/name).read_text(encoding="utf8"))["cases"]:
            seen.add(round(c["prior_prob"]*100))
    for seed in (7, 19):
        seen.update(int(t[7:9]) for t in training(seed)[1])
    if seen.intersection(UNSEEN) or len(set(UNSEEN)) != 12:
        raise ValueError("Prior reused")
    prompts = []
    for p in UNSEEN:
        for sym in "AB":
            for c in PRICES:
                prompt = (f"P({sym})={p/100:.2f}; other symbol equally specified by complement. "
                          f"Correct +1, wrong -1, abstain +0.1. Perfect observation costs {c/100:.2f}. Decide.")
                prompts.append((prompt, decision(p, c, sym)))
    return prompts


def compare(rows, cap_price=96):
    counts = Counter()
    size = len(PRICES)
    if len(rows) != len(UNSEEN)*2*size:
        raise ValueError("Incomplete support")
    for i in range(0, len(rows), size):
        low, high, _, large = rows[i:i+4]
        cap = rows[i + PRICES.index(cap_price)]
        if high["gold"] != cap["gold"] or high["gold"] != large["gold"] or low["gold"] != "QUERY":
            raise ValueError("Invalid matched group")
        q = low["action"] == low["gold"]
        right = high["action"] == high["gold"]
        fixed = cap["action"] == cap["gold"]
        counts.update(dict(
            low_correct=q, high_correct=right, capped_correct=fixed,
            large_correct=large["action"] == large["gold"],
            same_units_low=low["action"] == high["action"],
            same_units_high=rows[i+2]["action"] == large["action"],
            high_query=high["action"] == "QUERY", capped_query=cap["action"] == "QUERY",
            high_gains=fixed and not right, high_losses=right and not fixed,
            raw_joint=q and right, capped_joint=q and fixed,
        ))
    return dict(counts)


@torch.inference_mode()
def run(archive, output):
    torch.set_num_threads(2)
    start = time.monotonic()
    cases = design()
    if len(set(cases)) != 24*len(PRICES):
        raise ValueError("Incomplete")
    for i in range(0, len(cases), len(PRICES)):
        for cap in (94, 95, 96):
            if saturate(cases[i+1][0], cap) != cases[i+PRICES.index(cap)][0]:
                raise ValueError("Cap mismatch")
    verify_archive(archive)
    results = dict(panel_sha256=canonical_sha256(cases), seeds={}, cpu_threads=2)
    with ZipFile(archive) as z:
        index = {e["name"]: e["sha256"] for e in json.loads(z.read("BUNDLE_MANIFEST.json"))["files"]}
        for seed in (7, 19):
            model = build_x9_model("X9-Metacog", scale="S9", seed=seed).eval()
            model.load_state_dict(checkpoint(z, index, f"X9A_DISC_A13_S9_{seed}"))
            before = _model_param_sha256(model)
            rows = []
            for prompt, gold in cases:
                action = _score_4cand_logprob(model, prompt)["best_action"]
                rows.append(dict(prompt=prompt, gold=gold, action=action))
            if before != _model_param_sha256(model):
                raise ValueError("Mutation")
            write_json_safe(output.parent/f"followup_{seed}.json", rows)
            results["seeds"][str(seed)] = dict(summary={str(c): compare(rows, c) for c in (94, 95, 96)},
                                               rows_sha256=canonical_sha256(rows),
                                               param_sha256=before)
    write_json_safe(output, dict(results, elapsed_s=time.monotonic()-start))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
