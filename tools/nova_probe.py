"""Frozen transfer and representation diagnostics. No optimizer, no parameter edits."""

import argparse
import gzip
import json
from pathlib import Path
import zipfile
import torch
from torch.nn import functional as F
from experiments.nova.model import batch
from tools.nova_custody import ARMS, SEEDS, load, write, check, digest
from tools.nova_receipts import FAMILIES, wires


def primary(z, s):
    for family in FAMILIES:
        data = gzip.decompress(z.read(f"seed-{s}/primary/{family}.json.gz"))
        rows = [json.loads(line) for line in data.splitlines()]
        x = torch.Tensor([r["support"][0] for r in rows])
        y = torch.Tensor([r["support"][1] for r in rows])
        q = torch.Tensor([r["q"] for r in rows])
        t = torch.Tensor([r["truth"] for r in rows])
        a = torch.zeros_like(x[:, 0])
        for i, r in enumerate(rows):
            a[i, wires(family, r["ids"])] = 1
        yield (x, y, q, t, a), rows


def probe(m, inputs, arm=None, skip=None):
    results = dict(
        bits=0,
        queries=0,
        seen=0,
        seen_right=0,
        hits=0,
        cases=0,
        loss=0.0,
        bit_count_disagreements=0,
    )
    for (x, y, q, t, a), rows in inputs:
        if skip is None:
            z = m(x, y)
        else:
            from experiments.nova.model import evidence, third_order

            h = m.input(evidence(x, y))
            if skip != "moments" and m.interaction is not None:
                h = h + m.interaction(third_order(x, y))
            for layer in m.blocks:
                h = layer(h)
            if skip != "twins":
                for layer in m.twins:
                    h = layer(h)
            z = m.out(h).squeeze(-1)
        p = m.predict(x, y, q, z)
        seen = (q[:, :, None] == x[:, None]).all(-1).any(-1)
        good = (p >= 0.5) == t
        results["loss"] += float(
            F.binary_cross_entropy_with_logits(z, a)
            + F.binary_cross_entropy(0.98 * p + 0.01, t)
        ) * len(x)
        results["seen"] += int(seen.sum())
        results["seen_right"] += int((seen & good).sum())
        results["bits"] += int(good.sum())
        results["queries"] += p.numel()
        results["cases"] += len(x)
        for j, v in enumerate(a):
            # The judge knows arity. It is never passed to the readout.
            results["hits"] += int(bool(v[z[j].topk(int(v.sum())).indices].all()))
            if rows and arm and not skip:
                results["bit_count_disagreements"] += int(
                    int(good[j].sum()) != rows[j]["scores"][arm + "_direct"]["correct"]
                )
    results["loss"] /= results["cases"]
    return results


@torch.no_grad()
def run(z, out):
    id_data = [(batch(6971, i, 16, enriched=True), None) for i in range(12)]
    table = {}
    for s in SEEDS:
        data = list(primary(z, s))
        for arm in ARMS:
            m = load(z, s, arm)
            pre = digest(m)
            results = {
                "in_distribution": probe(m, id_data),
                "primary": probe(m, data, arm),
            }
            if arm == "grown50":
                for part in ["moments", "twins"]:
                    results["without_" + part] = probe(m, data, skip=part)
            check(digest(m) == pre, "mutation")
            table[f"{s}-{arm}"] = results
            print(s, arm, results["primary"]["hits"], flush=True)
            del m
    write(out / "probe.json", table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with zipfile.ZipFile(args.archive) as z:
        run(z, args.out)
