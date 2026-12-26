"""Executable objections to the interpretation of earlier BALAH results."""

import json
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.dia import world_dia as w
from experiments.dia.dia_unified import AnRqUnifiedMind, _train_core
from experiments.v10.briareus_v4 import RoPESpanParser

TRUE = np.array([w.SKILL_TABLES[i] for i in range(24)])
PAIRS = np.stack([b[a] for a in TRUE[:18] for b in TRUE[:18]])
BUDGETS = (0, 1, 2, 3, 4, 8, 12, 16, 24, 32)


def reference():
    result = {"pairs": len(PAIRS), "distinct": len(np.unique(PAIRS, axis=0))}
    for k in range(1, 5):
        supports = np.array(list(combinations(range(18), k)))
        scores, unique = [], []
        for gold in TRUE[18:]:
            ok = (PAIRS == gold)[:, supports].all(-1)
            count = ok.sum(0)
            agree = (PAIRS[:, 18:] == gold[18:]).mean(1)
            scores.extend(agree @ ok / count)
            unique.extend(count == 1)
        result[k] = {
            "expected": float(np.mean(scores)),
            "unique": float(np.mean(unique)),
            "cases": len(scores),
        }
    return result


def legacy(seed):
    torch.manual_seed(seed)
    core = AnRqUnifiedMind().skill_core
    opt = torch.optim.Adam(core.parameters(), lr=0.45)
    device = torch.device("cpu")
    for i, ids in enumerate((w.STAGE1_IDS, w.STAGE2_IDS, w.STAGE3_IDS)):
        _train_core(
            core,
            opt,
            ids,
            seed + 10 * (i + 1),
            [260, 220, 220][i],
            device,
            batch_size=64,
        )
        core.consolidate_skills(ids)
    # Reproduce both direct skill edits. The separate teacher and interface never
    # write the frozen tables and are excluded from both arms.
    opt = torch.optim.Adam(core.parameters(), lr=0.45)
    for offset, override in [(40, w.make_corrupted_skill_override(8)), (42, None)]:
        core.unlock_skill_for_revision(8)
        _train_core(
            core,
            opt,
            [8],
            seed + offset,
            120,
            device,
            batch_size=64,
            override_tables=override,
        )
        core.consolidate_skills([8])
    return core


def cached(tables):
    out = (tables[:, None] @ tables[None, :]).reshape(-1, 23, 23)
    _, inverse, sizes = np.unique(
        out.argmax(-1), axis=0, return_inverse=True, return_counts=True
    )
    return out, 1 / sizes[inverse.reshape(-1)]


def search(bank, prior, evidence, truth):
    # Independent uniform corruption model. No hard-coded zero-likelihood fallback.
    ll = np.log(prior)
    exact = np.ones(len(bank), dtype=bool)
    for x, y in evidence:
        ll = ll + np.log(0.98 * bank[:, x, y] + 0.02 / 23)
        exact &= bank[:, x].argmax(-1) == y
    p = np.exp(ll - ll.max())
    pred = ((p / p.sum()) @ bank[:, 18:].reshape(len(p), -1)).reshape(5, 23)
    return np.mean(pred.argmax(-1) == truth[18:]), int(exact.sum())


def matched(seed):
    core = legacy(seed)
    tables = core.consolidated_tables[:18].detach().numpy().copy()
    start = perf_counter()
    pairs, weight = cached(tables)
    cache_ms = 1000 * (perf_counter() - start)
    evidence = [[] for _ in range(6)]
    opt = torch.optim.Adam(core.parameters(), lr=0.30)
    fresh = AnRqUnifiedMind().skill_core
    fresh.compositional = False
    cold = torch.optim.Adam(fresh.parameters(), lr=0.30)
    curves = {}
    for i in range(max(BUDGETS) + 1):
        if i in BUDGETS:
            row = {}
            with torch.no_grad():
                for name, model in (("optimus", core), ("flat", fresh)):
                    pred = model.get_all_tables(w.STAGE4_IDS).argmax(-1).numpy()
                    row[name] = float((pred[:, 18:] == TRUE[18:, 18:]).mean())
            for name, bank, prior in (
                ("soft_pair", pairs, np.ones(len(pairs))),
                ("soft_function", pairs, weight),
                ("single", tables, np.ones(18)),
            ):
                start = perf_counter()
                scores = [
                    search(bank, prior, ev, gold)
                    for ev, gold in zip(evidence, TRUE[18:])
                ]
                row[name] = float(np.mean([a for a, _ in scores]))
                if name == "soft_pair":
                    row.update(
                        search_ms=1000 * (perf_counter() - start),
                        no_match=sum(n == 0 for _, n in scores),
                        likelihood_reads=len(pairs) * sum(map(len, evidence)),
                        distinct=sum(len(set(e)) for e in evidence),
                    )
            curves[i] = row
        if i == max(BUDGETS):
            break
        batch = w.make_single_skill_batch(
            w.STAGE4_IDS, seed + 70, i, 8, allowed_xs=w.TRAIN_XS
        )
        ids, xs, ys = [torch.tensor(batch[k]) for k in ("skill_id", "x", "y")]
        for j, x, y in zip(ids.tolist(), xs.tolist(), ys.tolist()):
            evidence[j - 18].append((x, y))
        for model, optimizer in ((core, opt), (fresh, cold)):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.nll_loss(model.forward_single(ids, xs), ys).backward()
            optimizer.step()
    return {
        "cache_ms": cache_ms,
        "cache_bytes": pairs.nbytes,
        "parent_acc": float(np.mean(tables.argmax(-1) == TRUE[:18])),
        "curve": curves,
    }


def parser_check():
    torch.manual_seed(61)
    parser = RoPESpanParser(32).eval()
    read = torch.nn.Linear(32, 256, bias=False)
    out = []
    for n in (4, 12, 32):
        prefix = torch.arange(1, n + 1)[None]
        xy = torch.cat((prefix, torch.tensor([[71, 72, 73]])), 1)
        alt = torch.cat((prefix, torch.tensor([[81, 82, 83]])), 1)

        def predict(seq, n=n):
            return read(parser.encode_sequence(seq)[0])[:, n - 1]

        score = predict(xy)
        score[0, 0].backward()
        out.append(
            {
                "length": n,
                "suffix_delta": float((score - predict(alt)).detach().abs().max()),
                "truncated_delta": float(
                    (score - predict(prefix)).detach().abs().max()
                ),
                "pad_delta": float(
                    (score - predict(torch.nn.functional.pad(xy, (0, 3))))
                    .detach()
                    .abs()
                    .max()
                ),
                "suffix_gradient": float(parser.byte_emb.weight.grad[71:74].norm()),
            }
        )
        parser.zero_grad()
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = {"privileged": reference(), "parser": parser_check(), "same_stream": {}}
    for seed in (701, 727, 751):
        result["same_stream"][seed] = matched(seed)
        print(seed, result["same_stream"][seed]["curve"][12], flush=True)
        Path(sys.argv[1]).write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )
