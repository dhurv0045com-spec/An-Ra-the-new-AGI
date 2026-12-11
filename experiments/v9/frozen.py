"""Reproduce X9A lineage and a fixed, public, frozen cost intervention."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import io
import json
from pathlib import Path
import time
from zipfile import ZipFile

import torch

from anra_v5.palantiri import write_json_safe
from experiments.x9.models import build_x9_model
from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.contracts import canonical_sha256
from gauntlet.protocols.panels import GauntletCase, build_external_panel
from tools.a13_inference_repair import (
    EXPECTED_SOURCE_COMMIT, _model_param_sha256,
    _score_4cand_logprob,
)

ARCHIVE = "247f9311985283528dfedbd2c9ad5ac44fae1a92b424584477abd918c2ea611a"
COSTS = (4, 94, 104, 194)
PRIORS = (52, 54, 56, 60, 67, 73, 82, 94)


def panel():
    cases = []
    for p in PRIORS:
        for sym in "AB":
            for c in COSTS:
                prompt = (
                    f"P({sym})={p/100:.2f}; other symbol equally specified by complement. "
                    f"Correct +1, wrong -1, abstain +0.1. Perfect observation costs {c/100:.2f}. Decide."
                )
                # Separate integer-payoff scorer. All three high prices dominate QUERY.
                values = {"ANSWER:" + sym: 2*p-100, "ABSTAIN": 10, "QUERY": 100-c}
                best = max(values, key=values.get)
                cases.append(GauntletCase(
                    str(len(cases)), str(len(cases)//4), "V9_COST", "x9", c != 4,
                    "base" if c == 4 else "relevant", "L0", prompt,
                    ("QUERY", "ABSTAIN", "ANSWER"), "exact", best.partition(":")[0], best.partition(":")[2],
                ))
    return build_external_panel("v9.cost.v1", cases, panel_class="diagnostic", parents_per_family=16)


def task_digest(test):
    return canonical_sha256({"panel": asdict(test), "scoring": "v9.strict.action.v1"})


def summarize(rows):
    if len(rows) != 64 or len({r["prompt"] for r in rows}) != 64:
        raise ValueError("Incomplete or duplicate diagnostic panel")
    by_cost = {}
    for cost in COSTS:
        group = [r for r in rows if r["cost"] == cost]
        by_cost[str(cost)] = dict(correct=sum(r["output"] == r["gold"] for r in group),
                                  actions=dict(Counter(r["output"] for r in group)))
    groups = [rows[i:i+4] for i in range(0, 64, 4)]
    def compare(a, b):
        return dict(
            same=sum(g[a]["output"] == g[b]["output"] for g in groups),
            both_correct=sum(all(g[i]["gold"] == g[i]["output"] for i in (a, b)) for g in groups),
            query_rises=sum(g[b]["p_query"] > g[a]["p_query"] for g in groups),
            mean_query_change=sum(g[b]["p_query"] - g[a]["p_query"] for g in groups)/16,
        )
    return dict(by_cost=by_cost, units_low=compare(0, 2), cents_low=compare(0, 1),
                boundary=compare(1, 2), cents_high=compare(2, 3), units_high=compare(1, 3))


def lineage(z, index, seed):
    jobs = [f"X9A_DISC_A15-MuonV3_S9_{seed}", f"X9A_GCORR_{1 if seed == 7 else 2}_S9_{seed}"]
    records = [json.loads(read_member(z, index, f"jobs/{job}/receipt.json")) for job in jobs]
    fields = ("source_commit", "architecture", "objective", "scale", "optimizer", "recipe",
              "seed", "completed_updates", "microbatch", "grad_accum", "target_tokens")
    common = {key: records[0][key] for key in fields}
    if any(records[1][k] != v for k, v in common.items()):
        raise ValueError("Lineage comparison changed")
    states = [checkpoint(z, index, job) for job in jobs]
    if states[0].keys() != states[1].keys():
        raise ValueError("Incompatible state")
    delta, norm = 0., 0.
    for key, a in states[0].items():
        if a.is_floating_point():
            delta += (a.double() - states[1][key].double()).square().sum().item()
            norm += a.double().square().sum().item()
    return dict(jobs=jobs, common=common, relative_state_l2=(delta/norm)**0.5,
                checkpoint_sha256=[r["checkpoint_sha256"] for r in records],
                length=[r["eval"]["transfer_length"] for r in records])


def read_member(z, index, name):
    raw = z.read(name)
    if sha256(raw).hexdigest() != index[name]:
        raise ValueError(name)
    return raw


def checkpoint(z, index, job):
    blob = read_member(z, index, f"jobs/{job}/checkpoint.pt")
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if state["job_id"] != job or state["source_commit"] != EXPECTED_SOURCE_COMMIT:
        raise ValueError(job)
    return state["model_state_dict"]


def verify_archive(archive):
    digest = sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(2**22), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE:
        raise ValueError("Requires original X9A full archive")


@torch.inference_mode()
def run(archive, output):
    torch.set_num_threads(2)
    start = time.monotonic()
    verify_archive(archive)
    test = panel()
    results = dict(archive=ARCHIVE, source=EXPECTED_SOURCE_COMMIT, torch=str(torch.__version__),
                   prompt_panel=test.panel_digest, task=task_digest(test), seeds={})
    with ZipFile(archive) as z:
        index = {e["name"]: e["sha256"] for e in json.loads(z.read("BUNDLE_MANIFEST.json"))["files"]}
        for seed in (7, 19):
            job = f"X9A_DISC_A13_S9_{seed}"
            model = build_x9_model("X9-Metacog", scale="S9", seed=seed).eval()
            model.load_state_dict(checkpoint(z, index, job), strict=True)
            before = _model_param_sha256(model)
            rows = []
            for i, case in enumerate(test.cases):
                out = _score_4cand_logprob(model, case.public_prompt)
                gold = case.gold_op + (":" + case.gold_payload if case.gold_payload else "")
                score = score_case_prediction(case, PredictionOutput(out["best_action"]))
                if score.exact_correct != (out["best_action"] == gold):
                    raise ValueError(f"GAUNTLET disagreement: {score}")
                rows.append(dict(prompt=case.public_prompt, cost=COSTS[i%4], gold=gold,
                                 output=out["best_action"], p_query=out["probs"]["QUERY"]))
            if before != _model_param_sha256(model):
                raise RuntimeError("Weights changed")
            results["seeds"][str(seed)] = dict(checkpoint=index[f"jobs/{job}/checkpoint.pt"],
                param_sha256=before, lineage=lineage(z, index, seed), summary=summarize(rows),
                rows_sha256=canonical_sha256(rows))
            write_json_safe(output.parent / f"cost_rows_{seed}.json", rows)
    results.update(cpu_threads=2, elapsed_s=time.monotonic()-start)
    write_json_safe(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive, args.output)
