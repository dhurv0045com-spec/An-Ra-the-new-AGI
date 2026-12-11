"""Post-hoc diagnostic only. Replay published Confirmation-96, never a new holdout."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import torch

from anra_v5.palantiri import write_json_safe
from experiments.v9.audit import REPAIR, decision
from experiments.v9.frozen import verify_archive, checkpoint
from experiments.x9.models import build_x9_model
from experiments.v9.readout import factor, PRICE
from tools.a13_inference_repair import _model_param_sha256, _score_4cand_logprob


def saturate(prompt, cap):
    """Only for the fixed +1/-1/+0.1 perfect-information game."""
    if "Correct +1, wrong -1, abstain +0.1. Perfect observation costs " not in prompt or cap <= 90:
        raise ValueError("Uncertified cap or utility")
    _, price = factor(prompt)
    return PRICE.sub(f"{min(price, cap)/100:.2f}", prompt)


def paired(rows):
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair"]].append(row["output"] == row["gold"])
    if len(pairs) != 96 or any(len(v) != 2 for v in pairs.values()):
        raise ValueError("Expected 96 complete pairs")
    return {key for key, v in pairs.items() if all(v)}


@torch.inference_mode()
def evaluate(archive, output):
    start = time.monotonic()
    torch.set_num_threads(2)
    verify_archive(archive)
    cases = json.loads((REPAIR/"LOCKED_CONFIRM_96_PROTOCOL.json").read_text(encoding="utf8"))["cases"]
    data = (REPAIR/"GAUNTLET_CONFIRM_PER_CASE_ROWS.jsonl").read_text(encoding="utf8")
    result = {}
    with ZipFile(archive) as z:
        index = {e["name"]: e["sha256"] for e in json.loads(z.read("BUNDLE_MANIFEST.json"))["files"]}
        for seed in (7, 19):
            model = build_x9_model("X9-Metacog", scale="S9", seed=seed).eval()
            model.load_state_dict(checkpoint(z, index, f"X9A_DISC_A13_S9_{seed}"))
            before = _model_param_sha256(model)
            original = {r["case_id"]: r["final_output"] for r in map(json.loads, data.splitlines())
                        if r["policy"] == "legal_4cand_decoder" and r["seed"] == seed}
            cache, details = {}, {}
            for cap in (None, 95, 94):
                rows = []
                for c in cases:
                    old = c["prompt"]
                    text = saturate(old, cap) if cap else old
                    p = round(100*c["prior_prob"])
                    gold = decision(p, factor(text)[1], c["sym"])
                    if gold != c["expected_action"]:
                        raise ValueError("Invalid intervention")
                    if text != old and text not in cache:
                        cache[text] = _score_4cand_logprob(model, text)["best_action"]
                    pred = original[c["case_id"]] if text == old else cache[text]
                    rows.append(dict(pair=c["pair_id"], output=pred, gold=gold, changed=text != old,
                                     case=c["case_id"], original=original[c["case_id"]]))
                wins = paired(rows)
                if cap is None:
                    baseline = wins
                details[str(cap)] = dict(pairs=len(wins), gains=len(wins-baseline), losses=len(baseline-wins),
                    correct=sum(r["output"] == r["gold"] for r in rows),
                    edited=sum(r["changed"] for r in rows),
                    aa_actions=dict(Counter(r["output"] for r in rows if r["pair"].startswith("C_AA"))),
                    aa_pairs=sum(k.startswith("C_AA") for k in wins))
                write_json_safe(output.parent/f"replay_{seed}_{cap}.json", rows)
            if before != _model_param_sha256(model):
                raise ValueError("Weights changed")
            result[str(seed)] = dict(policies=details, unique_inferences=len(cache), param_sha256=before)
    write_json_safe(output, dict(seeds=result, elapsed_s=time.monotonic()-start, cpu_threads=2))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
