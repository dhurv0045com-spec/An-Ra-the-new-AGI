"""Read-only audit of the Meridian DIA-32 export. Never deserialize checkpoints."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

PANELS = ("rare", "third", "alternating")
RATES = ("0", "15", "30")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_handoffs(r, jobs, base):
    out = {}
    for j in jobs:
        name = j["name"]
        with ZipFile(io.BytesIO(r.read(name + "/handoff.zip"))) as hand:
            m = json.loads(hand.read("EVALUATION_HANDOFF_MANIFEST.json"))
            if (
                m["model_id"] != name
                or m["source_commit_sha"] != base
                or m["checkpoint_file"] != "checkpoint.pt"
            ):
                raise ValueError(name + " manifest")
            h = hashlib.sha256()
            with hand.open("checkpoint.pt") as f:
                for buf in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(buf)
            if h.hexdigest() != m["checkpoint_sha256"]:
                raise ValueError(name + " hash")
            for key in hand.namelist():
                if key.endswith(".py") and hand.read(key) != r.read(
                    "code/" + Path(key).name
                ):
                    raise ValueError(name + " snapshot")
            out[name] = h.hexdigest()
    return out


def verify_histories(z, rounds):
    count = 0
    for row in rounds:
        folder = f"late/sweep/round-{row['round']:05}/{row['run']}/"
        for part, n in (("smoke", 4), ("study", 64)):
            prefix = folder + part + "/"
            rows = [json.loads(z.read(prefix + f"life-{j}.json")) for j in range(n)]
            actual = hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()
            ).hexdigest()
            if actual != json.loads(z.read(prefix + "report.json"))[
                "history_digest"
            ] or (part == "study" and actual != row["digest"]):
                raise ValueError(prefix + "history mismatch")
            count += n
    return count


def dia31(z, status):
    rows = status["DIA31"]["rounds"]
    check(len(rows) >= 4, "missing primary block")
    for index, row in enumerate(rows):
        folder = f"late/sweep/round-{index:05}/"
        check(row == json.loads(z.read(folder + "verified.json")), "receipt mismatch")
        prefix = folder + row["run"] + "/study/"
        report = json.loads(z.read(prefix + "report.json"))
        paired = report["missing_after"]["paired"]
        check(
            row["round"] == index
            and row["rate"] == report["missing_rate"] == (0.1, 0.3, 0.5, 0.7)[index % 4]
            and row["digest"] == report["history_digest"]
            and row["compact"] == paired["renew_vs_compact"]
            and row["reset"] == paired["renew_vs_cold"]
            and prefix + "interrupted.json" not in z.NameToInfo,
            "invalid sweep round",
        )
    passed = all(rows[1][k][1] > 0 for k in ("compact", "reset"))
    check(passed == status["DIA31"]["primary_pass"], "DIA31 decision drift")
    groups = {}
    for rate in (0.1, 0.3, 0.5, 0.7):
        rounds = [r for r in rows if r["rate"] == rate]
        groups[str(rate)] = dict(
            n=len(rounds),
            **{
                k: dict(
                    mean_pp=mean(q[k][0] for q in rounds),
                    positive_lower=sum(q[k][1] > 0 for q in rounds),
                )
                for k in ("compact", "reset")
            },
        )
    return dict(
        primary=rows[1],
        passed=passed,
        verified=len(rows),
        rates=groups,
        interrupted={
            n: json.loads(z.read(n))
            for n in z.namelist()
            if n.startswith("late/sweep/") and n.endswith("interrupted.json")
        },
    )


def robustness(results, status):
    comparison = {}
    for w in ("512", "0"):
        paired = []
        totals = {arm: Counter() for arm in ("clean", "corrupt")}
        for seed in (401, 409, 419):
            counts = {}
            for arm in totals:
                metrics = results[f"robust-{w}-{seed}-{arm}"]["metrics"]["robustness"]
                counts[arm] = {}
                for rate in RATES:
                    cells = [metrics[p][rate] for p in PANELS]
                    check(
                        all(
                            c["n"] == 1024 and 0 <= c["correct"] <= 1024 for c in cells
                        ),
                        "incorrect panel size",
                    )
                    counts[arm][rate] = sum(c["correct"] for c in cells)
                totals[arm].update(counts[arm])
            paired.append(
                dict(
                    seed=seed,
                    **{k: counts["corrupt"][k] - counts["clean"][k] for k in RATES},
                )
            )
        passed = (
            all(t["30"] > 0 for t in paired) and sum(t["0"] for t in paired) >= -92.16
        )
        check(
            status["DIA32"][w] == {"extra_correct_of_3072": paired, "pass": passed},
            "DIA32 decision drift",
        )
        comparison[w] = dict(
            totals=totals, n_per_rate=9216, paired=paired, passed=passed
        )
    return comparison


def united(results, status):
    totals = {}
    for w in ("512", "0"):
        totals[w] = Counter()
        for seed in (307, 311, 313):
            name = f"united-{w}-{seed}"
            metrics = results[name]["metrics"]
            counts = {
                a: sum(metrics[p][a]["correct"] for p in PANELS)
                for a in metrics["rare"]
            }
            check(counts == status["united"][name]["correct"], "active counts drift")
            totals[w].update(counts)
    return totals


def echo_pairs(results, path):
    # Historical references are not part of the original GPU job count.
    rivals = ("echo", "recurrent", "local", "recent", "rates")
    groups = {}
    missing = []
    with ZipFile(path) as echo:
        for name, d in results.items():
            cfg = d["tag"]["cfg"]
            if cfg["arm"] != "janus2":
                continue
            w, seed, course = cfg["width"], cfg["seed"], cfg["course"]
            for arm in rivals:
                key = f"{course}-{w}-{seed}-{arm}/result.json"
                if key not in echo.NameToInfo:
                    missing.append(key)
                    continue
                old = json.loads(echo.read(key))
                c = old["tag"]["config"]
                check(
                    (c["width"], c["seed"], c["curriculum"], c["arm"])
                    == (w, seed, course, arm)
                    and c["batch"] == cfg["batch"]
                    and c["steps"] == cfg["steps"]
                    and c["test_batch"] == 1024
                    and c["objects"] == 16
                    and old["cold_replay"],
                    "Echo mismatch",
                )
                gains = {
                    k: old["metrics"][k]["brier"] - v["brier"]
                    for k, v in d["metrics"].items()
                    if k != "ablation"
                }
                check(len(gains) == 6, "incomplete Brier panel")
                groups.setdefault(f"{w}-{course}", {}).setdefault(arm, {})[seed] = mean(
                    gains.values()
                )
    return dict(archive_sha256=sha(path), missing=missing, paired_brier_gains=groups)


def audit(path, echo=None, deep=False):
    with ZipFile(path) as z:

        def load(name):
            return json.loads(z.read(name))

        check(len(z.NameToInfo) == len(z.infolist()), "duplicate entries")
        status, plan, workers = map(
            load, ("STATUS.json", "meridian-plan.json", "workers.json")
        )
        check(
            status["version"] == plan["version"]
            and not status["pending"]
            and not status["errors"],
            "incomplete export",
        )
        jobs = plan["jobs"]
        results = {j["name"]: load(j["name"] + "/result.json") for j in jobs}
        check(
            len(results)
            == len(jobs)
            == status["new_complete"]
            == status["planned"]
            == 54,
            "unexpected scope",
        )
        check(
            {j["job_id"] for j in load("DIA32-plan.json")["jobs"]}
            == {
                f"robust-{j['width']}-{j['course']}-{j['seed']}"
                for j in jobs
                if j["name"].startswith("robust-")
            },
            "DIA32 plan mismatch",
        )
        stages = Counter()
        for j in jobs:
            name = j["name"]
            d = results[name]
            check(
                d["tag"]["cfg"] == j
                and d["tag"]["version"] == status["version"]
                and d["cold_replay"]
                and d["curve"][-1]["step"] == j["steps"]
                and name + "/handoff.zip" in z.NameToInfo,
                name,
            )
            for stage in (
                ("stage0", "stage1")
                if j["arm"] == "janus2"
                else ("stage0", "before_training", "stage1")
            ):
                counts = load(f"{name}/{stage}/GAUNTLET_GPU_SCORECARD.json")["counts"]
                check(
                    not counts["FAIL"]
                    and not counts["ADAPTER_ERROR"]
                    and counts["PASS"] > 0,
                    name + " " + stage,
                )
                stages[stage] += 1
        sym = [
            n
            for n in z.namelist()
            if n.startswith("symbolic/DIA") and n.endswith(".json")
        ]
        check(
            len(sym) == status["symbolic_files"] == status["symbolic_target"]
            and all("result" in load(n) for n in sym),
            "symbolic scope",
        )
        coverage = load("coverage.json")
        for family, g in coverage.items():
            check(
                g["counts"] == load(f"stage2/{family}/campaign.json")["counts"],
                "stage2 drift",
            )
        schedule = {}
        for panel in ("drift", "long", "stable", "elastic", "new_length"):

            def exact(course, seed):
                return results[f"full-512-{seed}-{course}"]["metrics"][panel]["full"][
                    "exact"
                ]

            deltas = [
                exact("interleaved", s) - exact("blocked", s) for s in (701, 727, 751)
            ]
            check(
                abs(
                    mean(deltas)
                    - status["complete_groups"]["full-512-interleaved vs blocked"][
                        panel
                    ]["mean"]
                )
                < 1e-12,
                "schedule drift",
            )
            schedule[panel] = deltas
        summary = dict(
            archive=path.name,
            base=plan["base"],
            version=plan["version"],
            workers=workers,
            jobs=len(jobs),
            updates=sum(j["steps"] for j in jobs),
            stages=stages,
            coverage=coverage,
            devices=Counter(r["tag"]["device"] for r in results.values()),
            model_sizes=Counter(str(r["parameters"]) for r in results.values()),
            optimizer_resume_files=sum(
                Path(n).name == "resume.pt" for n in z.namelist()
            ),
            symbolic_files=len(sym),
            symbolic_panels={k: v["correct"] for k, v in status["panels"].items()},
            late_studies=status["late_studies"],
            DIA31=dia31(z, status),
            DIA32=robustness(results, status),
            active=united(results, status),
            interleaved_minus_blocked=schedule,
            scientifically_complete=status["scientifically_complete"],
        )
        if deep:
            check(z.testzip() is None, "CRC failure")
            hashes = verify_handoffs(z, jobs, plan["base"])
            summary["integrity"] = dict(
                archive_sha256=sha(path),
                crc_checked=len(z.infolist()),
                matched_checkpoints=len(hashes),
                unique_checkpoints=len(set(hashes.values())),
                lifetime_records=verify_histories(z, status["DIA31"]["rounds"]),
            )
    if echo:
        summary["echo_posthoc"] = echo_pairs(results, echo)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--echo", type=Path)
    p.add_argument(
        "--deep",
        action="store_true",
        help="Read all archive bytes, checkpoint hashes and DIA-31 life records.",
    )
    args = p.parse_args()
    print(json.dumps(audit(args.archive, args.echo, args.deep), indent=2))
