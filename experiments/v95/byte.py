"""V94 byte evaluation plus independent held-out depth 8-12 panel."""

import copy
import random
from functools import lru_cache

import torch

from anra_v5.elendril.representation import UTF8, SpecialToken
from experiments.v94 import scaling
from experiments.x9.data import canonical_bucket, make_comp_case, public_oracle_solve
from v5_model.core import packed_layout

build = scaling.build
loss = scaling.loss


@lru_cache(maxsize=16)
def _panel(seed, tiny):
    rng = random.Random(f"v95-byte-long-{seed}")
    original = scaling._depth_panel(seed, 2 if tiny else 128)
    seen = {r["canonical_key"] for r in original}
    out = []
    for depth in range(8, 13):
        count = 0
        while count < (2 if tiny else 32):
            row = make_comp_case(
                start=rng.randrange(13),
                ops=rng.choices(("INC", "ADD5", "MUL2", "INV_NEG"), k=depth),
            )
            key = row["canonical_key"]
            if key in seen or canonical_bucket(key) == "train":
                continue
            seen.add(key)
            out.append(row)
            count += 1
    return out


@torch.inference_mode()
def evaluate(model, arm, seed):
    result = scaling.evaluate(model, arm, seed)
    tiny = bool(getattr(model, "v93_tiny", False))
    panel = _panel(seed, tiny)
    device = next(model.parameters()).device
    predictions = []
    for i in range(0, len(panel), 8):
        group = panel[i : i + 8]
        seqs = [
            [
                UTF8.bos_id,
                *UTF8.encode(row["prompt"]),
                UTF8.special(SpecialToken.ANSWER),
            ]
            for row in group
        ]
        starts = [len(row) for row in seqs]
        for _ in range(12):
            tokens = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(row) for row in seqs], batch_first=True
            ).to(device)
            pos, mask = packed_layout(torch.zeros_like(tokens), torch_module=torch)
            logits = model.core(tokens, pos, mask)
            ends = torch.tensor([len(row) - 1 for row in seqs], device=device)
            next_ids = (
                logits[torch.arange(len(seqs), device=device), ends].argmax(-1).tolist()
            )
            for row, token in zip(seqs, next_ids, strict=True):
                if row[-1] != UTF8.eos_id:
                    row.append(token)
            if all(row[-1] == UTF8.eos_id for row in seqs):
                break
        predictions.extend(
            [row[start:] for row, start in zip(seqs, starts, strict=True)]
        )
    result["v95_long"] = {"panel": copy.deepcopy(panel), "tokens": predictions}
    return result


def replay(result):
    scores = scaling.replay(result)
    tiny = len(result["decision"]["worlds"]) == 4
    extra = result["v95_long"]
    panel = _panel(result["seed"], tiny)
    if extra["panel"] != panel or len(extra["tokens"]) != len(panel):
        raise ValueError("Long panel or output length mismatch")
    correct = []
    for row, tokens in zip(panel, extra["tokens"], strict=True):
        if (
            not isinstance(tokens, list)
            or not 1 <= len(tokens) <= 12
            or any(type(x) is not int or x < 0 for x in tokens)
        ):
            raise ValueError("Invalid long prediction")
        target = public_oracle_solve(row["prompt"])
        if target is None or target != row["target"]:
            raise ValueError("Long panel oracle mismatch")
        correct.append(tokens == [*UTF8.encode(target), UTF8.eos_id])
    for depth in range(8, 13):
        hits = [
            hit
            for row, hit in zip(panel, correct, strict=True)
            if row["depth"] == depth
        ]
        scores[f"v95_depth_{depth}"] = sum(hits) / len(hits)
    scores["v95_long"] = sum(correct) / len(correct)
    return scores
