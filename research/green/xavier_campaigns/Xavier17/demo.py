# Edit these four input and output examples. The last three serve as replies.
examples = [
    ("A.7#X", "a-7x"),
    ("#B.r_", "b-r_"),
    ("M.#2x ", "m-2x "),
    (" Y.#Q", " y-q"),
]
new_inputs = ["Sample.#4", "New.Item#2", "Keep THIS_Tag"]
arm = "isolated"

def preview(examples, new_inputs, arm):
    import math
    import torch
    sys.path.insert(0, str(source))
    import worlds
    from xavier17 import load_model, logits

    if len(examples) != 4 or len({a for a,b in examples}) != 4:
        raise ValueError("Provide four different inputs.")
    names, _, _, descriptors = worlds.library("text")
    def apply(expr, value):
        for op in expr:
            value = worlds.change(value, op)
        return value

    evidence = [[float(apply(expr, a) != b) for a,b in examples] for expr in names]
    feasible = [expr for expr, errors in zip(names, evidence) if not any(errors)]
    if not feasible:
        print("No supported transformation fits all four examples. No action taken.")
        return
    cost = [2 * first + math.log(9) * sum(others) for first, *others in evidence]
    # All examples have been supplied, so we can rerank the full library.
    ids = sorted(range(len(names)), key=cost.__getitem__)[:8]
    features = []
    for i in ids:
        first, *feedback = evidence[i]
        features.append([first / 2] + [0.] * 7 + feedback + [1-v for v in feedback] +
            [first / 4, sum(feedback)/3, math.log(9)/3, cost[i]/8] + descriptors[i].tolist())
    net = load_model(output / f"x17-1701-{arm}" / "xavier17.pt")
    with torch.inference_mode():
        scores = logits(net, torch.tensor([features], device="cuda"),
                        torch.tensor([[cost[i] for i in ids]], device="cuda"), 8)[0]
    selected = max((j for j,i in enumerate(ids) if cost[i] == 0), key=lambda j: float(scores[j]))
    expr = names[ids[selected]]
    print("Consistent programs", len(feasible), "| Preferred program", expr)
    for value in new_inputs:
        possibilities = {apply(p, value) for p in feasible}
        if len(possibilities) > 1:
            print(repr(value), "needs another example", len(possibilities), "possible outputs")
        else:
            print(repr(value), "->", repr(apply(expr, value)))
    del net
    torch.cuda.empty_cache()

preview(examples, new_inputs, arm)
