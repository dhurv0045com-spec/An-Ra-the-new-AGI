"""Audit what an explicit executor can read from already published development prompts."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "hexcore-grand-validation/results/kaggle-review/evidence/predictions"


def execute(tokens, permutation=False):
    marker = tokens.index(63)
    facts = {}
    for i in range(3, marker):
        if tokens[i] not in (44, 59, 47, 124):
            continue
        x, op, y = tokens[i-3:i]
        if not (65 <= x <= 80 and 97 <= op <= 120 and 65 <= y <= 80):
            continue
        if facts.setdefault((x, op), y) != y:
            raise ValueError("Conflicting public clauses")
    if permutation:
        first = tokens[marker+2]
        mapping = {source:target for (source,verb),target in facts.items() if verb == first}
        if len(mapping) == len(set(mapping.values())) == 15:
            states = set(range(65,81))
            missing, = states - mapping.keys()
            remaining, = states - set(mapping.values())
            facts[missing, first] = remaining
    x = tokens[marker+1]
    for op in tokens[marker+2:]:
        x = facts.get((x,op))
        if x is None:
            return None
    return x


def run():
    groups = defaultdict(Counter)
    inputs = {}
    for item in json.loads((DATA / "map.json").read_text()):
        job, _, panel = item["member"].rpartition("/")
        if item["archive"] != "campaign" or panel != "public_predictions.jsonl":
            continue
        if item["heads"] not in inputs:
            decoded = []
            targets = defaultdict(Counter)
            with gzip.open(DATA / item["heads"],"rb") as f:
                for line in f:
                    family, task, depth, world, case, renderer, policy, tokens, target = json.loads(line.rstrip()+b"]")
                    prediction = execute(tokens)
                    completed = prediction
                    if family == "automata" and task == "composition" and prediction is None:
                        completed = execute(tokens, permutation=True)
                    key = family,task,depth,policy
                    digest = hashlib.sha256(bytes(tokens)).digest()
                    targets[key,digest][target] += 1
                    decoded.append((key,target,prediction,completed,digest))
            for key,target,prediction,completed,digest in decoded:
                if completed is not None:
                    assert completed == target
            multiplicities = Counter()
            for (key,digest),counts in targets.items():
                multiplicities[key] += max(counts.values())
            inputs[item["heads"]] = decoded,multiplicities
        with gzip.open(DATA / item["answers"],"rb") as f:
            decoded,multiplicities = inputs[item["heads"]]
            for (key,target,prediction,completed,digest),line in zip(decoded,f,strict=True):
                hit = int(line[:-2]) == target
                known = prediction is not None
                counts = groups[(job,)+key]
                counts["n"] += 1
                counts["with_permutation"] += completed is not None
                counts["empirical_ceiling_hits"] = multiplicities[key]
                counts["solved"] += known
                counts["model_hits"] += hit
                counts["hits_when_solved"] += hit and known
                counts["executor_errors"] += known and prediction != target
    assert sum(x["n"] for x in groups.values()) == 503808
    assert sum(x["executor_errors"] for x in groups.values()) == 0
    with (HERE/"public_execution.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["job","family","task","depth","policy","rows","fully_visible","model_hits","model_hits_fully_visible","executor_errors","with_automata_permutation_rule","max_hits_by_exact_token_string"])
        for key,c in sorted(groups.items()):
            writer.writerow([*key,c["n"],c["solved"],c["model_hits"],c["hits_when_solved"],c["executor_errors"],c["with_permutation"],c["empirical_ceiling_hits"]])
    for task in ("composition","retrieval","new_a","new_b"):
        for policy in ("random","twin"):
            subset = [c for (_,_,t,depth,p),c in groups.items() if t==task and p==policy and depth==32]
            if subset:
                print(task,policy,dict(sum(subset,Counter())))


if __name__ == "__main__":
    run()
