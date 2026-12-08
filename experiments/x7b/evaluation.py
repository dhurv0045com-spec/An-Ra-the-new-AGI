"""Resumable development panels, sharing the frozen X7 public-world scorer."""
import hashlib
import json
from pathlib import Path
import time

import torch

from experiments.x7.analysis import rescore
from experiments.x7.custody import digest, write_json
from experiments.x7.evaluation import evaluate_panel
from experiments.x7.tasks import X7_22_FAMILIES, analyze_x7_failures


class LengthBatches:
    def __init__(self, model, size):
        self.model = model
        self.size = size

    def eval(self):
        self.model.eval()
        return self

    def to(self, device):
        self.model.to(device)
        return self

    def generate_bytes_batch(self, prompts, *, max_new_bytes_list, **kwargs):
        ordered = sorted(range(len(prompts)), key=lambda i: (max_new_bytes_list[i], len(prompts[i].encode())))
        outputs = [None] * len(prompts)
        for offset in range(0, len(ordered), self.size):
            idx = ordered[offset:offset + self.size]
            predictions = self.model.generate_bytes_batch(
                [prompts[i] for i in idx], max_new_bytes_list=[max_new_bytes_list[i] for i in idx], **kwargs
            )
            for i, pred in zip(idx, predictions, strict=True):
                outputs[i] = pred
        return outputs


def weight_identity(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(digest([name, str(value.dtype), list(value.shape)]).encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def evaluate_resumable(model, split, seed, per_family, *, device, folder, step,
                       spec_hash, deadline, families=None, batch_size=8):
    if split != "dev" or per_family < 1 or batch_size < 1:
        raise ValueError("Chunked evaluation is development-only and requires positive counts")
    families = list(families or X7_22_FAMILIES)
    if len(set(families)) != len(families) or not set(families) <= set(X7_22_FAMILIES):
        raise ValueError("Unknown or duplicate family")
    cache = Path(folder) / "eval-chunks" / str(step)
    cache.mkdir(parents=True, exist_ok=True)
    identity = digest(["x7b-dev-singleton-v1", weight_identity(model), spec_hash, seed, step, per_family, batch_size])
    records = []
    longest = 0
    proxy = LengthBatches(model, batch_size)
    for family in families:
        path = cache / (family + ".json")
        if path.exists():
            rec = json.loads(path.read_text())
            if rec["identity"] != identity or rec["digest"] != digest(rec["panel"]):
                raise ValueError("Incompatible or damaged development shard")
            panel = rec["panel"]
        else:
            if time.time() + max(10, longest * 1.5) >= deadline:
                raise TimeoutError("Development evaluation deferred before next family")
            started = time.monotonic()
            panel = evaluate_panel(proxy, split, seed, per_family, families=[family],
                                   device=device, batch_size=2*per_family)
            elapsed = time.monotonic() - started
            rec = dict(identity=identity, panel=panel, digest=digest(panel), seconds=elapsed)
            write_json(path, rec)
        longest=max(longest, rec["seconds"])
        rescore(panel)
        if len(panel["records"]) != per_family or any(r["family"] != family for r in panel["records"]):
            raise ValueError("Wrong family shard membership")
        records.extend(panel["records"])
    strata = {}
    for key in ("family", "support"):
        strata[key] = {}
        for val in sorted({r[key] for r in records}):
            rows = [r for r in records if r[key] == val]
            correct = sum(r["four_view_joint"] for r in rows)
            strata[key][val] = dict(n=len(rows), joint_correct=correct, four_view_joint_rate=correct/len(rows))
    n = len(records)
    correct = sum(r["four_view_joint"] for r in records)
    result=dict(schema="elendril-x7-panel-v1",seed=seed,split=split,families=families,
                pairs=n,worlds=2*n,view_renderers=[0,1],distinct_renderer_views=True,
                records=records,strata=strata,four_view_joint=dict(n=n,correct=correct,rate=correct/n),
                marginal_accuracy=sum(sum(r["individual_correct"]) for r in records)/(4*n),
                failure_analysis=analyze_x7_failures([
                    dict(correct=r["four_view_joint"],family=r["family"],support=r["support"],
                         diagnostic="success" if r["four_view_joint"] else "unclassified") for r in records]))
    rescore(result)
    return result

