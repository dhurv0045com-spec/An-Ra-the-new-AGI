"""Summarize a union of saved session outputs without selecting on sealed scores."""

import json
from functools import lru_cache
from pathlib import Path

from .analysis import paired_report, matched_time_points
from .custody import write_json
from .design import SEEDS, FRESH, TOP


def build_report(root, roots, done, final):
    @lru_cache(maxsize=8)
    def panel(job, kind):
        name = (
            f"dev-{done[job]['state']['step']}.json"
            if kind == "dev"
            else kind + ".json"
        )
        path = next(
            (Path(r) / job / name for r in roots if (Path(r) / job / name).exists()),
            None,
        )
        if path is None:
            raise FileNotFoundError(f"Missing view evidence for {job}/{name}")
        return json.loads(path.read_text())

    comparisons = {}

    def compare(name, active, ctrl, seeds, kind):
        aids = [active.format(s=s) for s in seeds]
        bids = [ctrl.format(s=s) for s in seeds]
        missing = [
            k
            for k in aids + bids
            if k not in done
            or (kind != "dev" and k not in final["independent_confirmation"])
        ]
        if missing:
            comparisons[name] = dict(status="INCOMPLETE_COHORT", missing=missing)
            return
        comparisons[name] = paired_report(
            {s: panel(k, kind) for s, k in zip(seeds, aids)},
            {s: panel(k, kind) for s, k in zip(seeds, bids)},
        )

    for arch, control in zip(
        TOP, ("P-Ref+-Sham", "C-READ+-Single", "C-REL+-NoMessage")
    ):
        compare(
            "scale-" + arch,
            "S5_" + arch + "_S50_{s}",
            "S5_" + arch + "_S20_{s}",
            SEEDS,
            "dev",
        )
        compare(
            "mechanism-" + arch,
            "S3_" + arch + "_S20_{s}",
            "S3_" + control + "_S20_{s}",
            SEEDS,
            "dev",
        )
        for kind in ("confirm", "ood_transfer"):
            compare(
                kind + "-scale-" + arch,
                "S5_" + arch + "_S50_{s}",
                "S5_" + arch + "_S20_{s}",
                SEEDS,
                kind,
            )
            compare(
                kind + "-" + arch,
                "S7_" + arch + "_S20_{s}",
                "S7_" + control + "_S20_{s}",
                FRESH,
                kind,
            )
    for ctrl in ("D-GRAFT+-Parent", "D-GRAFT+-DenseCtrl", "D-GRAFT+-Sham"):
        compare(
            "graft-" + ctrl,
            "S6_D-GRAFT+_S20_{s}",
            "S6_" + ctrl + "_S20_{s}",
            SEEDS,
            "dev",
        )
        for kind in ("confirm", "ood_transfer"):
            compare(
                kind + "-graft-" + ctrl,
                "S7_replicate-D-GRAFT+_S20_{s}",
                "S7_replicate-" + ctrl + "_S20_{s}",
                FRESH,
                kind,
            )
    time_matches = {}
    for a in TOP:
        for s in SEEDS:
            ids = [f"S5_{a}_{z}_{s}" for z in ("S20", "S50")]
            if all(k in done for k in ids):
                time_matches[f"{a}-{s}"] = matched_time_points(
                    *(done[k]["state"]["landmarks"] for k in ids)
                )
    from anra_v5.planthir.design import holm_bonferroni_adjust

    confirm_p = {
        k: v["paired_seed_randomization_p"]
        for k, v in comparisons.items()
        if k.startswith(("confirm-", "ood_transfer-"))
        and "paired_seed_randomization_p" in v
    }
    adjusted = holm_bonferroni_adjust(confirm_p) if confirm_p else {}
    write_json(
        root / "COMPARISONS.json",
        dict(
            primary=comparisons,
            confirmatory_holm=adjusted,
            matched_worker_seconds=time_matches,
            interpretation="Intervals resample training seeds and paired parent worlds within family. Three seeds are exploratory.",
        ),
    )
