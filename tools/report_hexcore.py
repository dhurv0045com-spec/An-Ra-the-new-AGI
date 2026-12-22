import zipfile, json, hashlib, statistics, csv, math
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(sys.argv[1])
r = lambda k: json.loads(z.read(k + ".json"))
sha = lambda b: hashlib.sha256(b).hexdigest()
mf = {x["name"]: x["sha256"] for x in r("BUNDLE_MANIFEST")["files"]}
assert len(z.namelist()) == len(mf) + 1 and set(mf) == set(z.namelist()) - {
    "BUNDLE_MANIFEST.json"
}
for name, h in mf.items():
    assert sha(z.read(name)) == h, name
assert r("identity")["source"] == "60e1e673fa09b3fa4e7608d65de3dcfdfc23193f"
assert r("STATUS")["training_complete"] and not r("identity")["smoke"]
plan = r("development_plan")
assert plan == json.loads(
    (Path(__file__).resolve().parents[1] / "research/green/plan.json").read_bytes()
)
metrics = {x["job"]["job_id"]: x for x in r("metrics")}
scores = {}
count = 0
for j in plan["jobs"]:
    id = j["job_id"]
    b = j["block_id"]
    m = r(id + "/result")
    assert m == metrics[id] and m["job"] == j and not m["smoke"]
    for n, h in m["hashes"].items():
        if n != "weights.pt":
            assert mf[id + "/" + n] == h
    obs = {}
    for c in r(id + "/cases"):
        count += 1
        if b.startswith("E06"):
            if not c["id"].startswith("sensor-"):
                continue
            v = (c["low"]["utility"] + c["high"]["utility"]) / 2
        elif b.startswith("E03"):
            v = statistics.mean(
                x == y for x, y in zip(c["prediction"], c["target"], strict=True)
            )
        elif b == "X6":
            v = float(all(c["valid_utf8"]) and c["prediction"] == c["target"])
        elif b == "acquire":
            v = float(all(p == c["target"] for p in c["predictions"]))
        else:
            if (
                b == "E01"
                and c["endpoint"] == "iid"
                or b == "E02"
                and c["endpoint"] == "singular"
            ):
                continue
            v = float(c["prediction"] == c["target"])
        assert abs(v - c["score"]) < 1e-6 and c["id"] not in obs, id
        obs[c["id"]] = v
    mean = statistics.fmean(obs.values())
    assert abs(mean - m["metrics"]["primary"]) < 1e-6, id
    scores[j["arm_id"], j["init_seed"]] = (mean, obs.keys())
rows = []
for c in r("contrasts"):
    ds = []
    for p in c["pairs"]:
        a, b = [scores[c[q], p["seed"]] for q in ("treatment_arm", "control_arm")]
        assert (
            a[1] == b[1]
            and len(a[1]) == p["n"]
            and abs(a[0] - b[0] - p["difference"]) < 1e-7
        )
        ds.append(a[0] - b[0])
    assert abs(statistics.mean(ds) - c["mean"]) < 1e-7
    rows.append(
        [
            c["block_id"],
            c["treatment_arm"],
            c["control_arm"],
            *ds,
            c["mean"],
            c["endpoint"],
        ]
    )
print("verified", count, len(scores), len(rows), len(mf))
arms = sorted({a for a, s in scores})


def save(name, data):
    with (out / name).open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(data)


save(
    "Hexcore_comparisons.csv",
    [
        [
            "block",
            "candidate",
            "control",
            "delta_7",
            "delta_19",
            "delta_41",
            "mean_delta",
            "endpoint",
        ],
        *rows,
    ],
)
data = [
    [
        a,
        *[scores[a, s][0] for s in (7, 19, 41)],
        statistics.mean(scores[a, s][0] for s in (7, 19, 41)),
    ]
    for a in arms
]
save("Hexcore_arms.csv", [["arm", "seed_7", "seed_19", "seed_41", "mean"], *data])
fails = [
    [*x["jobs"], v["test_id"], v["reason"]]
    for x in r("paired_stage2")
    for v in x["verdicts"]
    if v["status"] == "FAIL"
]
save("Hexcore_flags.csv", [["control", "candidate", "test", "reason"], *fails])
diag = []
for block in ["Mcore", "Mscale", "Mwide"]:
    for arm in ["joint", "fixed", "no_whitening"]:
        for seed in [7, 19, 41]:
            jid = f"{block}-{block}_{arm}-{seed}"
            cases = r(jid + "/cases")
            for label, subset in [("all", cases)] + [
                (f"domain{d}", [c for c in cases if c["domain"] == d]) for d in range(4)
            ]:
                good = [c for c in subset if c["binding"] == c["observed_binding"]]
                mean = statistics.fmean
                diag.append(
                    [
                        block,
                        arm,
                        seed,
                        label,
                        len(subset),
                        len(good),
                        mean(c["score"] for c in subset),
                        mean(c["score"] for c in good) if good else None,
                        mean(c["paid"] for c in subset),
                        mean(c["cheap"] != c["expensive"] for c in subset),
                        mean(
                            c["score"] and c["edited"] == c["edited_target"]
                            for c in subset
                        ),
                    ]
                )
save(
    "scale.csv",
    [
        [
            "block",
            "arm",
            "seed",
            "slice",
            "rows",
            "binding_correct",
            "accuracy",
            "accuracy_given_binding_correct",
            "paid",
            "price_flip",
            "both_correct",
        ],
        *diag,
    ],
)
audit = dict(
    source=r("identity")["source"],
    archive_sha256=hashlib.file_digest(
        Path(sys.argv[1]).open("rb"), "sha256"
    ).hexdigest(),
    manifest_matches=len(mf),
    rows=count,
    updates=sum(m["optimizer_updates"] for m in metrics.values()),
    jobs=len(scores),
    comparisons=len(rows),
    flags=len(fails),
    external_weights=len(r("STORAGE")["external_weights"]),
    coverage=r("coverage")["counts"],
)
(out / "verification.json").write_text(json.dumps(audit, indent=2) + "\n")
for b in ["Mcore", "Mscale", "Mwide"]:
    print(
        b,
        [
            round(
                statistics.mean(
                    d[i]
                    for d in diag
                    if d[0] == b and d[1] == "joint" and d[3] == "all"
                ),
                4,
            )
            for i in range(6, 11)
        ],
    )
