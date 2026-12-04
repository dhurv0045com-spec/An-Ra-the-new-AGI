"""Executable primitive-to-composition probes for the ten C-family mechanisms."""
from __future__ import annotations

import random


def ladder_case(family: str, level: int, index: int) -> dict:
    """Build one public prompt and independently computed typed target."""
    d, i = int(level), int(index)
    rng = random.Random(f"x7b-ladder/{family}/{d}/{i}")
    if not 0 <= d <= 5:
        raise ValueError("level must be 0..5")
    if family == "C01_NOVEL_OP_INDUCTION":
        k = rng.randrange(1,17)
        values=rng.sample(range(17),d+3)
        demos=[(v,(v+k)%17) for v in values[:-1]]
        prompt=f"A single unknown shift modulo 17 maps inputs to outputs. Examples {demos}. Apply it to {values[-1]}. Output ANSWER:value."
        answer=(values[-1]+k)%17
    elif family == "C02_FST_RULE_COMPOSITION":
        names=rng.sample(list("ABCDEFG"),3);trans={}
        for sym in "01":
            perm=rng.sample(names,len(names))
            trans.update({(st,sym):t for st,t in zip(names,perm)})
        inp="".join(rng.choice("01") for _ in range(d+1)); st=start=rng.choice(names)
        table=list(trans.items());rng.shuffle(table)
        prompt=f"Start {start}. Transitions {table}. Read {inp} left to right. Return final state as ANSWER:state."
        for c in inp:st=trans[st,c]
        answer=st
    elif family == "C03_GRID_TRANSFORM_ARC":
        n=2+d//2
        grid=[[rng.randrange(4) for _ in range(n)] for _ in range(n)]
        sequence=[rng.choice(("rotate90","flip_horizontal","flip_vertical")) for _ in range(d+1)]
        out=grid
        for op in sequence:
            if op=="rotate90":out=[list(row) for row in zip(*out[::-1])]
            elif op=="flip_horizontal":out=[row[::-1] for row in out]
            else:out=out[::-1]
        prompt=f"Rotate clockwise for rotate90, reverse columns for flip_horizontal, reverse rows for flip_vertical. Apply {sequence} in order to {grid}. Output ANSWER:rows separated by /."
        answer="/".join("".join(map(str,row)) for row in out)
    elif family=="C04_COMPOSITIONAL_SCAN":
        actions=rng.sample(list("LJR"),3);names=("turn","jump","run")
        clauses=[];seq=[]
        for _ in range(d+1):
            k=rng.randrange(3);repeat=rng.randint(1,2 if d<3 else 3)
            clauses.append(names[k]+(" twice" if repeat==2 else " thrice" if repeat==3 else ""))
            seq.extend([actions[k]]*repeat)
        prompt=f"Map {dict(zip(names,actions))}. Perform in order: "+" then ".join(clauses)+". Output ANSWER:letters with no spaces."
        answer="".join(seq)
    elif family=="C05_RELATIONAL_GRAPH_CF":
        names=rng.sample(list("ABCDEFGHIJKLMNOPQRSTUV"),d+5);path=names[:d+2]
        edges=list(zip(path,path[1:]))+[(names[-2],names[-1])];rng.shuffle(edges)
        prompt=f"Directed edges={edges}. Start {path[0]}, follow {d+1} edges. Output ANSWER:node."
        answer=path[-1]
    elif family=="C06_OPEN_WORLD_DEDUCTION":
        names=rng.sample(list("ABCDEFGHIJKLMNOPQRSTUV"),d+4)
        path=names[:d+2];goal=path[-1]
        rules=list(zip(path,path[1:])); start=path[0] if i%2==0 else names[-1];rng.shuffle(rules)
        prompt=f"Directed implications {rules}. Only known fact {start}. Is {goal} derivable? Output ANSWER:YES or ANSWER:UNKNOWN."
        answer="YES" if start==path[0] else "UNKNOWN"
    elif family == "C07_HIERARCHICAL_LISTOPS":
        vals = [rng.randrange(1, 9) for _ in range(d + 2)]
        value = vals[0]
        expr = str(vals[0])
        for j, val in enumerate(vals[1:]):
            op = "MAX" if (j + i) % 2 == 0 else "MIN"
            value = max(value, val) if op == "MAX" else min(value, val)
            expr = f"({op} {expr} {val})"
        prompt = f"Evaluate ListOps expression {expr}. Output ANSWER:value."
        answer = value
    elif family == "C08_ADAPTIVE_MEMORY_REVISION":
        key = "K"
        values = [str(rng.randrange(10)) for _ in range(d + 2)]
        events = [f"set {key}={v}" for v in values]
        prompt = f"Apply the events in order: {events}. What is the current {key}? Output ANSWER:value."
        answer = values[-1]
    elif family == "C09_METACOGNITION_SELF_CHECK":
        supported = i % 2 == 0
        evidence = f"Evidence directly states result={i % 7}" if supported else "Evidence is absent; no result is stated"
        prompt = f"Evidence: {evidence}. Should you answer or abstain? Output ANSWER:ANSWER or ANSWER:ABSTAIN."
        answer = "ANSWER" if supported else "ABSTAIN"
    elif family == "C10_LANGUAGE_MATH_TRANSFER":
        a, b, c = rng.randrange(2, 12), rng.randrange(2, 9), rng.randrange(1, 6)
        prompt = f"A box starts with {a} items. It receives {b} groups of {c} items each, then {d} single items are removed. How many remain? Output ANSWER:value."
        answer = a + b * c - d
    else:
        raise ValueError(f"Unknown family: {family}")
    return {"case_id": f"{family}-L{d}-{i}", "family": family,
            "level": f"L{d}", "prompt": prompt,
            "target": f"ANSWER:{answer}", "gold": f"ANSWER:{answer}"}


def evaluate_ladder(model, *, device, seed=0, per_cell=32, families=None, levels=None):
    """Score all designated primitive/composition levels with raw generations."""
    from .design import COGNITIVE_FAMILIES
    families = tuple(families or COGNITIVE_FAMILIES)
    if any(f not in COGNITIVE_FAMILIES for f in families) or per_cell < 1:
        raise ValueError("invalid ladder panel")
    levels = tuple(range(6) if levels is None else map(int, levels))
    if not levels or any(not 0 <= l <= 5 for l in levels):
        raise ValueError("levels must be a nonempty subset of 0..5")
    rows = [ladder_case(f, l, seed * per_cell + i)
            for f in families for l in levels for i in range(per_cell)]
    model.eval()
    scored = []
    for offset in range(0, len(rows), 16):
        chunk = rows[offset:offset + 16]
        outputs = model.generate_bytes_batch(
            [r["prompt"] for r in chunk], max_new_bytes_list=[96] * len(chunk),
        )
        for row, output in zip(chunk, outputs, strict=True):
            text = str(output.get("text", ""))
            normalized = text.strip()
            correct = normalized == row["target"]
            got, expected = normalized.encode("utf-8"), row["target"].encode("utf-8")
            divergence = next((k for k, (a, b) in enumerate(zip(got, expected)) if a != b), min(len(got), len(expected)))
            scored.append({**row, "prediction": text, "normalized_prediction": normalized,
                           "correct": correct, "first_divergence": None if correct else divergence})
    by_cell = {}
    for fam in families:
        for level in levels:
            cell = [r for r in scored if r["family"] == fam and r["level"] == f"L{level}"]
            by_cell[f"{fam}/L{level}"] = {"n": len(cell), "correct": sum(r["correct"] for r in cell),
                                           "accuracy": sum(r["correct"] for r in cell) / len(cell)}
    return {"schema": "elendril-x7b-ladder-v1", "seed": seed,
            "families": list(families), "levels": list(levels), "per_cell": per_cell,
            "cases": len(scored), "by_family_level": by_cell, "records": scored}

