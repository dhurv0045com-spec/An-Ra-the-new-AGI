"""Replay original certificates in a scratch directory and test scope boundaries."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
MAGNETO = HERE.parents[1] / "Magneto"


def read(path):
    return json.loads(path.read_bytes())


def replay():
    source = MAGNETO / "certificates"
    registry = read(MAGNETO / "MATHEMATICAL_RESULT_REGISTRY.json")
    filename = "magneto_certificate_results.json"
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for script in source.glob("*.py"):
            shutil.copyfile(script, folder / script.name)
        subprocess.run([sys.executable, "-I", "run_all_magneto_certificates.py"],
                       cwd=folder, check=True, timeout=180)
        result = read(folder / filename)
    saved = read(source / filename)
    for receipt in (result, saved):
        receipt.pop("elapsed_sec")
        digest = receipt.pop("sha256_receipt")
        canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
        assert sha256(canonical).hexdigest() == digest == registry["certificate_sha256_receipt"]
    assert result == saved and result["suites_passed"] == result["suites_total"] == 6
    observed = [row["result_id"] for suite in result["suites"] for row in suite["results"]]
    expected = [row["id"] for row in registry["theorems"]] + [
        "SC-12..SC-16", "SC-BRIDGE-01", "SC-BRIDGE-02", "SC-BRIDGE-03"]
    assert sorted(observed) == sorted(expected)
    return {"sha256": digest, "records": observed, "named_theorems": len(registry["theorems"]),
            "suites": result["suites_passed"], "scripts": {
                p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for p in sorted(source.glob("*.py"))}}


def operator_checks():
    def compose(left, right):
        return tuple(left[i] for i in right)

    def evaluate(word):
        state = tuple(range(4))
        for op in word:
            state = compose(op, state)
        return state

    operators = ((1, 2, 3, 0), (1, 0, 2, 3), (2, 3, 0, 1), (3, 0, 1, 2))
    maps = {evaluate(w) for w in product(operators, repeat=6)}
    assert len(maps) <= 24
    # Same MSE recurrence as SC-BRIDGE-03 when E is fixed and orthogonal.
    # R(t+1) = R(t)(I - rate E^T E). Initial T=0 matches every arm exactly.
    response = compose((2, 3, 1, 0), (3, 0, 1, 2))
    crossings = []
    for encoder in permutations(range(4)):
        inverse = tuple(encoder.index(i) for i in range(4))
        solution = compose(response, inverse)
        assert compose(solution, encoder) == response
        error = F(len(response), 16)
        steps = 0
        while error >= F(1, 10000):
            error *= F(88, 100) ** 2
            steps += 1
        crossings.append(steps)
    assert len(set(crossings)) == 1
    return {"length_six_words": 4**6, "distinct_functions": len(maps),
            "bank": operators, "permutation_encoders": len(crossings),
            "updates_to_mse_below_1e_minus_4_across_all_encoders": sorted(set(crossings))}


def revision_checks():
    def trace(repair, corrupt, start, cost, horizon):
        accuracy = [start]
        for _ in range(horizon):
            accuracy.append(repair + (1-repair-corrupt)*accuracy[-1])
        utility = [2*p - 1 - t*cost for t,p in enumerate(accuracy)]
        return {"accuracy": list(map(str, accuracy)), "utility": list(map(str, utility)),
                "maximizers": [t for t,u in enumerate(utility) if u == max(utility)]}

    oscillating = trace(F(3,4), F(3,4), F(9,10), F(1,20), 3)
    assert oscillating["accuracy"] == ["9/10","3/10","3/5","9/20"]
    tied = trace(F(1,2), F(1,10), F(1,2), F(2,5), 4)
    assert tied["maximizers"] == [0,1]
    control = trace(F(1,2), F(1,10), F(1,2), F(1,20), 6)
    assert control["maximizers"] == [3]
    # A second answer that repeats the first on rejection has the same marginal
    # accuracy as the independent generator, but conveys no new information.
    accepted_correct, rejected = F(81,100), F(18,100)
    net = {}
    for label, conditional_accuracy in (("independent", F(9,10)), ("repeat", F(1,2))):
        correct = accepted_correct + rejected * conditional_accuracy
        gain = 2*(correct-F(9,10)) - (1+rejected)*F(1,25)
        net[label] = {"accuracy": str(correct), "utility_gain": str(gain)}
    assert net["repeat"]["utility_gain"] == "-59/1250"
    assert net["independent"]["utility_gain"] == "121/1250"
    return {"reference": control, "negative_persistence": oscillating,
            "price_tie": tied, "generate_verify": net}


def scan_checks():
    # Row state s maps to s A + b. Two coordinates with noncommuting projections.
    def transform(state, matrix):
        return tuple(sum(a*b for a,b in zip(state,col)) for col in zip(*matrix))

    def add(x,y):
        return tuple(a+b for a,b in zip(x,y))

    def combine(first, second):
        a,b = first
        c,d = second
        return tuple(transform(row,c) for row in a), add(transform(b,c),d)

    def apply(state, step):
        return add(transform(state,step[0]),step[1])

    def direct(state, event):
        key,value = event
        error = value - sum(x*y for x,y in zip(state,key))
        return add(state,tuple(error*x for x in key))

    def encode(event):
        key,value = event
        matrix = tuple(tuple(int(i==j) - u*v for j,v in enumerate(key))
                       for i,u in enumerate(key))
        return matrix,tuple(value*x for x in key)

    keys = [(1,0),(0,1),(F(3,5),F(4,5))]
    events = list(product(keys, (-1,0,1)))
    mismatches = reversed_changes = total = 0
    for seq in product(events,repeat=3):
        initial = (2,-3)
        state = initial
        for event in seq:
            state = direct(state,event)
        a,b,c = map(encode,seq)
        left = apply(initial,combine(combine(a,b),c))
        right = apply(initial,combine(a,combine(b,c)))
        mismatches += int(left != state or right != state)
        reversed_changes += int(apply(initial,combine(combine(c,b),a)) != state)
        total += 1
    assert mismatches == 0 and reversed_changes > 0
    return {"triples": total, "scan_mismatches": mismatches,
            "reversing_event_order_changes": reversed_changes}


def main():
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    report = {"replay": replay(), "operators": operator_checks(), "revision": revision_checks(),
              "scan": scan_checks()}
    HERE.joinpath("certificates.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
