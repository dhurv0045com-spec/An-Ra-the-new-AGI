"""Evaluate the exported networks in the same Python inference path used by the app."""

import hashlib
import json
import random
import zipfile

from switch_lab import BASE, Lab, Machine, Transition


def reference(obs, q):
    (x, a), (y, b) = list(obs.items())[:2]
    return (a + (q - x) * (b - a) * pow(y - x, -1, 11)) % 11


def panel_tests(panels, digest):
    results = {}
    for seed in (31, 47, 83):
        predictor = Transition(seed)
        assert (
            json.loads((BASE / f"steps_{seed}.json").read_text())["panel_sha256"]
            == digest
        )
        scores = {}
        for name, rows in panels.items():
            if name == "train":
                continue
            hits = ref = abstain = 0
            for row in rows:
                code = [ord(c) - 65 for c in row["prompt"]]
                obs = dict(zip(code[:6:2], code[1:6:2]))
                pred = predictor(obs, code[6])
                gold = ord(row["gold"]) - 65
                hits += pred == gold
                abstain += pred is None
                ref += reference(obs, code[6]) == gold
            scores[name] = dict(
                neural=hits, exact=ref, abstain=abstain, total=len(rows)
            )
        results[seed] = scores
    return results


def actions():
    rng = random.Random(848)
    rec = dict(
        cases=0,
        neural=0,
        first_untried=0,
        shuffled=0,
        exact=0,
        drift_detected=0,
        recovered=0,
        false_success=0,
    )
    for slope in (9, 10):
        for bias in range(11):
            for goal in range(11):
                m = Machine(slope, bias)
                lab = Lab(m, goal)
                for i in range(3):
                    lab.press(i)
                if goal in lab.observed.values():
                    continue
                rec["cases"] += 1
                candidate = lab.choose()
                assert candidate in range(3, 11)
                shuffled = list(range(3, 11))
                rng.shuffle(shuffled)
                exact = next(
                    k for k in range(3, 11) if reference(lab.observed, k) == goal
                )
                for name, key in (
                    ("first_untried", 3),
                    ("shuffled", shuffled[candidate - 3]),
                    ("exact", exact),
                ):
                    rec[name] += Machine(slope, bias).press(key) == goal
                lab.step()
                rec["neural"] += lab.last == goal
                # Shift by a nonzero amount. Require a fresh observation for success.
                m.offset = (bias + 1 + rng.randrange(10)) % 11
                lab.last = None
                response = lab.ask("Continue")
                rec["drift_detected"] += lab.revisions == 1
                rec["recovered"] += lab.last == goal
                rec["false_success"] += (
                    "Target reached" in response and lab.last != goal
                )
    return rec


def outside_family():
    rng = random.Random(115)
    model = Transition()
    accepted = correct = 0
    for _ in range(1000):
        outputs = list(range(11))
        rng.shuffle(outputs)
        pred = model(dict(enumerate(outputs[:3])), 3)
        accepted += pred is not None
        correct += pred == outputs[3]
    return dict(
        random_permutations=1000,
        forecasts=accepted,
        correct=correct,
        abstained=1000 - accepted,
    )


def main():
    with zipfile.ZipFile(BASE / "Sample/X16_RULE_EVIDENCE.zip") as z:
        data = z.read("panels.json")
        digest = hashlib.sha256(data).hexdigest()
        assert digest == json.loads(z.read("CHECKSUMS.json"))["panels.json"]
    result = dict(
        panels=panel_tests(json.loads(data), digest),
        tasks=actions(),
        outside=outside_family(),
    )
    print(result)
    (BASE / "lab_results.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
