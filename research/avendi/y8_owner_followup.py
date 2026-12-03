"""Rebuild Y8 post-run diagnostics from the immutable owner ZIP. Run from the repo root."""
import argparse
from collections import Counter
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import torch
from torch.nn.functional import normalize

from experiments.avendi_y4.models import ENT_TO_IDX

ARCHIVE_SHA = "49a33ecb6c50d69a7d6599dcd98cb0de8914636eebad80e6217d6cd4953dabdc"


def audit(path):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the audited Y8 owner archive")
    results = {}
    with ZipFile(path) as z:
        def result(job):
            return json.loads(z.read(f"jobs/{job}/result.json"))["value"]
        for seed in (7, 19, 41):
            out = {}
            exposures = set()
            for arm in ("categorical", "multihead", "continuous", "hybrid", "transformer"):
                for size in ("small", "large"):
                    v = result(f"scale-{arm}-{seed}-{size}-exposure")
                    assert v["metrics"]["rows_seen"] == 8192 and v["metrics"]["updates_completed"] == 512
                    exposures.add(v["exposure_digest"])
            assert len(exposures) == 1
            out["equal_exposure_digest"] = exposures.pop()
            out["paired_confirmation"] = {}
            for arm in ("categorical", "multihead", "continuous", "hybrid", "transformer"):
                by_size = {}
                for size in ("small", "large"):
                    job = f"scale_confirm-{arm}-{seed}-{size}-exposure"
                    rows = [json.loads(l) for l in z.read(f"jobs/{job}/predictions.jsonl").splitlines()]
                    by_size[size] = {r["case_id"]: r for r in rows}
                    assert len(by_size[size]) == len(rows) == 512
                small, large = by_size["small"], by_size["large"]
                assert small.keys() == large.keys()
                families = {}
                for case, a in small.items():
                    b = large[case]
                    assert all(a[k] == b[k] for k in ("family_id", "query", "live_rows", "depth", "gold"))
                    pair = families.setdefault(a["family_id"], [True, True, 0])
                    for i, r in enumerate((a, b)):
                        pair[i] &= r["prediction"] == r["gold"]
                    pair[2] += 1
                assert len(families) == 64 and all(n == 8 for _, _, n in families.values())
                cells = Counter((a, b) for a, b, _ in families.values())
                out["paired_confirmation"][arm] = [cells[x] for x in ((True, False), (False, True), (True, True), (False, False))]
            for size in ("small", "large"):
                job = f"scale-categorical-{seed}-{size}-exposure"
                base = f"jobs/{job}/"
                v = result(job)
                weights = torch.load(BytesIO(z.read(base + v["checkpoint"])), map_location="cpu", weights_only=True)["model"]
                emb = weights["emb.weight"][:64]
                q = emb @ weights["q_proj.weight"].T
                k = emb @ weights["k_proj.weight"].T
                scores = q @ k.T / emb.shape[1]**.5
                cosine = normalize(q) @ normalize(k).T
                rows = [json.loads(line) for line in z.read(base + v["predictions"]).splitlines()]
                assert {r["split"] for r in rows} == {"transfer"}
                counts = Counter()
                for r in rows:
                    graph = dict(r["live_rows"])
                    keys = [ENT_TO_IDX[e] for e in graph]
                    entity = r["query"]
                    for _ in range(r["depth"]):
                        idx = ENT_TO_IDX[entity]
                        native = keys[int(scores[idx, keys].argmax())] == idx
                        unit = keys[int(cosine[idx, keys].argmax())] == idx
                        counts["hops"] += 1
                        counts["native_correct"] += native
                        counts["cosine_correct"] += unit
                        counts["cosine_repairs"] += unit and not native
                        counts["cosine_breaks"] += native and not unit
                        entity = graph[entity]
                    assert entity == r["gold"]
                out[size] = dict(counts)
            info = result(f"mechanism-y8.information.learned_sequential-{seed}")["result"]["raw_cases"]
            diffs = [x["reward"]-x["direct_answer_baseline_reward"] for x in info]
            import random
            rng = random.Random(81203)
            boot = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(4000))
            out["realized_gain_vs_direct"] = [mean(diffs), boot[99], boot[3899]]
            results[seed] = out
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(audit(args.archive), indent=2))
