"""Use one DIA-71 fit on a public binary history. No family or label oracle."""

import argparse
import json
from pathlib import Path
import torch
from experiments.nova.engine import examples, binary
from experiments.nova.model import Nova
from experiments.nova.routes import (
    retrieve,
    augment,
    shortlist,
    mixed,
    extend,
    fast_posterior,
)
from tools.train_scout import restore
from tools.prism_predict import demo


@torch.no_grad()
def predict(model, request, route="pair"):
    x, y = examples(request["examples"], request["labels"])
    q = binary(request["queries"], 2)
    if x.shape != (48, 16) or q.shape[1] != 16:
        raise ValueError("Use 48 binary examples and queries with 16 columns")
    a, b, c = [torch.as_tensor(arr, dtype=torch.float32)[None] for arr in (x, y, q)]
    order = model(a, b)[0].argsort(descending=True, stable=True).numpy()
    if route == "adaptive":
        groups = extend(x, y.astype(int), order)
    else:
        groups = {"pair": shortlist, "mixed": mixed}[route](order)
    keys, matches = retrieve(x, y)
    chosen = augment(groups, keys)
    z = fast_posterior(x.astype("float32"), y.astype(int), chosen)
    p = Nova.predict(a, b, c, z)[0]
    return dict(
        route=route,
        shortlist=order[:8].tolist(),
        probes=1360,
        partial_matches=matches,
        unique_partial=len(keys),
        unique_verified=sum(map(len, chosen)),
        repeated_triples=56 if route == "adaptive" else 0,
        ranked_inputs=z[0].argsort(descending=True).tolist(),
        groups=[g.tolist() for g in chosen],
        probability_one=p.tolist(),
        answers=(p >= 0.5).int().tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument(
        "--route", choices=["pair", "mixed", "adaptive"], default="pair"
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--groups", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.input:
        request = json.loads(args.input.read_text(encoding="utf-8-sig"))
    else:
        request, gold = demo()
    result = predict(restore(args.fit), request, args.route)
    if not args.input:
        result["demo_correct_of_16"] = sum(
            a == b for a, b in zip(result["answers"], gold, strict=True)
        )
    if not args.groups:
        del result["groups"]
    print(json.dumps(result, indent=1))
