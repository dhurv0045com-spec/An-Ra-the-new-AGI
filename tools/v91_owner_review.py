"""V9.1 owner archive analysis. No weight deserialization or new evaluation."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from experiments.v91.data import panel
from experiments.v91.rescore import verify

SOURCE = "048e551d718e991de0567a2ac63cc8bfba9f9e36"
ARCHIVE = "2137d0eeeb2abbc2172f383e06065c36773c64cfba0603d2042f04c7932f179b"


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def audit(path, output):
    with path.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest() == ARCHIVE,
            "Wrong owner archive",
        )
    index = verify(path, SOURCE)
    with ZipFile(path) as z:

        def read(name):
            return json.loads(z.read(name))

        names = z.namelist()
        hashes = {r["name"]: r["sha256"] for r in read("BUNDLE_MANIFEST.json")["files"]}
        p = read("PRIMARY.json")
        c = read("COMPARISONS.json")
        stats = defaultdict(list)
        runs = {}
        for key in index["completed"]:
            r = read("receipts/" + key + ".json")
            binary = ("nominees" if r.get("nominee") else "weights") + "/" + key + ".pt"
            check(hashes[binary] == r["weights"], key)
            runs[key] = {
                k: r[k]
                for k in ("physical", "weights", "parameters", "peak_bytes", "elapsed")
            }
            stats[key.rsplit("-", 1)[0]].append(c["jobs"][key])
        slots = {}
        for k in names:
            if k.endswith("CHECKPOINT_TYPE_MANIFEST.json"):
                d = read(k)
                job = k.split("/")[1]
                check(
                    hashes[k.replace("CHECKPOINT_TYPE_MANIFEST.json", "state.pt")]
                    == d["model_sha256"]
                    == index["active_slots"][job],
                    job,
                )
                slots[job] = d["global_update"]
        coords = [read(k) for k in names if k.endswith("COORDINATOR_RECEIPT.json")]
        result = {
            "source": SOURCE,
            "protocol": index["protocol"],
            "archive_sha256": ARCHIVE,
            "archive_bytes": path.stat().st_size,
            "members": len(names),
            "active_updates": slots,
            "remaining": index["optional_pending"],
            "stop": index["reason"],
            "completed": len(runs),
            "devices": dict(Counter(r["physical"] for r in runs.values())),
            "worker_wave_seconds": sum(r["total_wall_seconds"] for r in coords),
            "coord_failures": sum(r["failed_count"] for r in coords),
            "updates": sum(index["registry"][k]["updates"] for k in runs),
            "peak_bytes": max(r["peak_bytes"] for r in runs.values()),
            "train_seconds": sum(r["train_seconds"] for r in c["jobs"].values()),
            "eval_seconds": sum(r["eval_seconds"] for r in c["jobs"].values()),
            "retries": sum(r["overflow_retries"] for r in c["jobs"].values()),
            "gates": p["gates"],
            "references": {
                k: {m: v[m] for m in ("joint", "regret_cents")}
                for k, v in p["references"].items()
            },
            "confirmation": {},
            "validation": {},
            "subjects": runs,
        }
        for name, group in stats.items():
            result["validation"][name] = {
                "n": len(group),
                "parameters": group[0]["parameters"],
                "curve": {
                    u: {
                        m: mean(a["curve"][u][m] for a in group)
                        for m in ("joint", "regret", "composition")
                    }
                    for u in group[0]["curve"]
                },
            }
        for label, contrasts in [
            ("validation_effects", c["effects"]),
            ("confirm_effects", p["contrasts"]),
        ]:
            result[label] = {
                k: {
                    **v["overall"],
                    "ci95": v["bootstrap"]["joint"]["ci95"],
                    "seeds": v["seeds"],
                    "families": v["families"],
                    "loo": v["leave_one_seed_out"],
                }
                for k, v in contrasts.items()
            }
        pairs = panel("confirm", False)
        result["price_errors"] = {}
        for key in names:
            if not key.startswith("confirmation/"):
                continue
            doc = read(key)
            arm = Path(key).stem.split("-")[1]
            metrics = doc["metrics"]
            totals = result["price_errors"].setdefault(arm, Counter())
            result["confirmation"][Path(key).stem] = {
                k: v for k, v in metrics.items() if k != "rows"
            }
            for i, pair in enumerate(pairs):
                valid = True
                for case, logits in zip(
                    pair["cases"],
                    doc["evidence"]["logits"][2 * i : 2 * i + 2],
                    strict=True,
                ):
                    d, prize, outside, cost = case["world"]
                    best = max(2 * d * prize, 10000 * outside)
                    margin = (prize - cost) * 10000 - best
                    buy = logits[0] >= max(logits[1:])
                    gold = margin > 0
                    actual = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")[
                        max(range(4), key=logits.__getitem__)
                    ]
                    valid &= actual == case["target"]
                    bucket = "near" if abs(margin) <= 40000 else "far"
                    totals[bucket] += 1
                    totals[bucket + "_wrong"] += buy != gold
                    totals["should_buy"] += gold
                    totals["miss"] += gold and not buy
                    totals["extra"] += buy and not gold
                    totals["fallback_wrong"] += (
                        not buy and not gold and actual != case["target"]
                    )
                    totals["purchase_regret_cents"] += (
                        abs(margin) / 10000 if buy != gold else 0
                    )
                check(valid == metrics["rows"][i]["correct"], key)
    output.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
