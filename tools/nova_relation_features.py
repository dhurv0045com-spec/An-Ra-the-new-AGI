"""Frozen S20-only feature cache. Gold and graph paths are never fed to the encoder."""

import gc
import json
import sys
from pathlib import Path

import torch

from janus_nova_two.archive import Campaign, check
from janus_nova_two.gauntlet_wiring import weight_digest
from janus_nova_two.relations import OPTIONS, Record, make_groups, oracle, parse
from janus_nova_two.specs import collate_byte_batch, encode_bytes
from tools.nova12_audit import guard, save
from tools.nova12_probes import panels


def cases(split):
    if split == "cold":
        from janus_nova_two.relations import branch_cases

        return {**make_groups(20397013, 48), **branch_cases(928232, 48)}
    data = make_groups(108053, 96, training=True)
    data.update(make_groups(455023, 32))
    for k, rows in panels().items():
        if k not in ["recent", "distant", "renamed"]:
            continue
        name = "archive_" + k
        data[name] = [
            Record(e["prompt"], e["gold"], name, f"{name}-{i // 2}", i % 2)
            for i, e in enumerate(rows)
        ]
        assert all(oracle(r.prompt) == r.gold for r in data[name])
    return data


@torch.no_grad()
def encode(m, prompts):
    device = m.embed.weight.device
    batches = []
    for start in range(0, len(prompts), 24):
        buf = [encode_bytes(p) for p in prompts[start : start + 24]]
        ids, mask = collate_byte_batch(buf, device=device)
        h = m.forward_with_aux(ids)["hidden"]
        batches.append(
            ((h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)).cpu()
        )
    return torch.cat(batches)


def extract(root, split):
    torch.set_num_threads(1)
    c = Campaign()
    data = cases(split)
    rows = [r for group in data.values() for r in group]
    prompts = [r.prompt for r in rows]
    check(len(set(prompts)) == len(rows), "duplicate prompt")
    q = [parse(p)[-1] for p in prompts]
    unique = sorted(set(q))
    for key, rec in c.jobs.items():
        if rec["tier"] != "s20":
            continue
        dest = root / key
        cache = dest / (split + ".pt")
        if cache.exists():
            continue
        receipt = json.loads((dest / "qualified.json").read_text())
        if split == "cold":
            check((dest / "lock.json").exists(), "lock first")
        stats = [guard()]
        print(key, len(rows), stats)
        m = c.load(key, "cuda:0")
        check(weight_digest(m) == receipt["digest"], "wrong model")
        embedded = encode(m, unique)
        z = embedded[[unique.index(u) for u in q]]
        full = encode(m, prompts)
        stats.append(guard())
        preds = []
        for start in range(0, len(rows), 128):
            chunk = prompts[start : start + 128]
            preds.extend(m.score_choices(chunk, [OPTIONS] * len(chunk), batch_size=32))
            stats.append(guard())
        check(weight_digest(m) == receipt["digest"], "mutated")
        scores = torch.tensor([[s[c] for c in OPTIONS] for s in preds])
        print(key, stats[-1])
        save(dest / (split + "_resources.json"), stats)
        torch.save(
            {"prompts": prompts, "query": z, "full": full, "scores": scores},
            cache.with_suffix(".tmp"),
        )
        cache.with_suffix(".tmp").replace(cache)
        del m
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    extract(Path(sys.argv[1]), sys.argv[2])
