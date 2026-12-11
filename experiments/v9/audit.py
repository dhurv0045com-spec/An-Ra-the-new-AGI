"""Independent public-support and evidence checks for the X9A A13 intervention."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
import sys

from anra_v5.palantiri import write_json_safe
from experiments.x9.data import x9_training_batch
from experiments.x9.donors import compute_public_structural_residual
from experiments.v9.frozen import panel, summarize, task_digest
from gauntlet.contracts import canonical_sha256
from gauntlet.protocols.panels import build_external_panel

ROOT = Path(__file__).resolve().parents[2]
REPAIR = ROOT / "Experiment Result/V8-X9/X9A/A13_INFERENCE_REPAIR"


def decision(p, c, sym, units=100):
    """Price coefficient on whole units varies. All values in integer cents."""
    price = (c // 100) * units + c % 100
    scores = {"QUERY": 100-price, "ABSTAIN": 10, "ANSWER:"+sym: 2*p-100,
              "ANSWER:"+("B" if sym == "A" else "A"): 100-2*p}
    if sorted(scores.values())[-2] == max(scores.values()):
        raise ValueError("Tied utility")
    return max(scores, key=scores.get)


def training(seed):
    halt = Counter()
    prompts = set()
    voi_rows = 0
    for step in range(384*2):
        for row in x9_training_batch(seed, step, recipe="metacog_voi_active", batch_size=8):
            target = row["target"]
            halt[int(compute_public_structural_residual(target) < 0.5)] += 1
            if row["family"] == "X8_VOI_BELIEF":
                voi_rows += 1
                prompts.add(row["prompt"])
                sym, p, cost = re.findall(r"P\(([AB])\)=0\.(\d\d);.*costs 0\.(\d\d)\.", row["prompt"])[0]
                if decision(int(p), int(cost), sym) != target:
                    raise ValueError("Unexpected target")
    return {"halt_target_counts": dict(halt), "voi_rows": voi_rows, "unique_voi": len(prompts),
            "unique_sha": canonical_sha256(sorted(prompts))}, prompts


def check_confirmation(seed):
    protocol = json.loads((REPAIR/"LOCKED_CONFIRM_96_PROTOCOL.json").read_text(encoding="utf8"))
    cases = {c["case_id"]: c for c in protocol["cases"]}
    data = (REPAIR/"GAUNTLET_CONFIRM_PER_CASE_ROWS.jsonl").read_text(encoding="utf8")
    rows = [r for r in map(json.loads, data.splitlines())
            if r["policy"] == "legal_4cand_decoder" and r["seed"] == seed]
    if len(rows) != 192 or {r["case_id"] for r in rows} != cases.keys():
        raise ValueError("Confirmation custody")
    counts = Counter()
    for row in rows:
        c = cases[row["case_id"]]
        p, cost = round(c["prior_prob"]*100), round(c["query_cost"]*100)
        correct = decision(p, cost, c["sym"])
        if correct != row["expected_action"] or (row["final_output"] == correct) != row["correct"]:
            raise ValueError(c["case_id"])
        if c["pair_type"] == "Answer<->Abstain":
            counts[row["final_output"]] += 1
    return dict(counts)


def audit(folder):
    evidence = json.loads((folder/"audit.json").read_text())
    base = panel()
    if evidence["task"] != task_digest(base) or evidence["prompt_panel"] != base.panel_digest:
        raise ValueError("Panel mismatch")
    changed = [replace(base.cases[0], gold_op="ABSTAIN"), *base.cases[1:]]
    mutant = build_external_panel(base.panel_id, changed, panel_class=base.panel_class, parents_per_family=16)
    summary = {"same_task_after_gold_edit": task_digest(base) == task_digest(mutant),
               "same_panel_digest_after_gold_edit": base.panel_digest == mutant.panel_digest}
    for seed in (7, 19):
        record = evidence["seeds"][str(seed)]
        rows = json.loads((folder/f"cost_rows_{seed}.json").read_text())
        if canonical_sha256(rows) != record["rows_sha256"] or summarize(rows) != record["summary"]:
            raise ValueError("Row hash or summary mismatch")
        train, prompts = training(seed)
        for row, case in zip(rows, base.cases, strict=True):
            s, p, whole, frac = re.findall(r"P\(([AB])\)=0\.(\d\d);.*costs (\d)\.(\d\d)\.", case.public_prompt)[0]
            c = 100*int(whole) + int(frac)
            if (case.public_prompt != row["prompt"] or row["cost"] != c
                    or decision(int(p), c, s) != row["gold"]):
                raise ValueError(case.case_id)
        summary[str(seed)] = dict(training=train, confirm_aa=check_confirmation(seed),
                                  overlap=[r["prompt"] for r in rows if r["prompt"] in prompts])
    write_json_safe(folder/"checks.json", summary)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
