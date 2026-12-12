"""Regression checks for the published V9 analysis, without owner weights."""
import json
from pathlib import Path
from statistics import mean

import pytest

from experiments.v9.evaluation import panel
from experiments.v9.plan import JOBS, PROTOCOL, SEEDS
from tools.v9_owner_review import ARCHIVE, SOURCE, analyze_panel, baselines, calc_area

DATA = json.loads((Path(__file__).resolve().parents[1]/"Experiment Result"/"V9"/
                   "combined_metrics.json").read_text(encoding="utf-8"))


def test_registry_and_custody():
    assert (DATA["archive_sha256"], DATA["protocol"], DATA["source"]) == (ARCHIVE, PROTOCOL, SOURCE)
    assert {f"{arm}-{seed}" for arm, group in DATA["fits"].items() for seed in group} == {j.id for j in JOBS}
    assert sum(r["retries"] for group in DATA["fits"].values() for r in group.values()) == 73
    assert len(DATA["matched_parameter_groups"]) == 5
    assert sum(sum(s["lane_counts"].values()) for s in DATA["sessions"].values()) == 110


def test_report_counts_and_confirmation():
    primary = DATA["primary"]
    assert primary["passed"] is False and primary["eligible_for_review"] is False
    for mode, count in (("full", 1062), ("free", 888)):
        rows = [DATA["confirmation"][f"A-{mode}-S1-ce-{s}"] for s in SEEDS]
        assert sum(f["both"] for row in rows for f in row["families"].values()) == count
        assert primary["overall"][mode+"_accuracy"] == pytest.approx(count/3840)
        for row in rows:
            assert sum(sum(t.values()) for t in row["confusion"].values()) == 1536
    assert primary["overall"]["gains"] - primary["overall"]["losses"] == 1062-888
    items = panel("confirm", False, False)
    truth = [c["target"] for p in items for c in p["cases"]]
    counts = analyze_panel(items, truth)["families"]
    assert all(row["both"] == 192 for row in counts.values())
    assert baselines(items) == DATA["references"]["primary"]
    assert DATA["references"]["primary"]["fee_below_prize"]["joint"] == 348/768
    with pytest.raises(ValueError):
        analyze_panel(items, truth[:-1])


def test_posthoc_probes_and_schedules():
    probes = DATA["validation_price_probe"]
    assert sum(r["original"]["identical_to_record"] for r in probes.values()) == 3200
    for mode, counts in (("full", [110, 70, 108, 102]), ("free", [105, 106, 116, 106])):
        group = [r for k,r in probes.items() if k.startswith("A-"+mode+"-")]
        assert [sum(r[probe]["both"] for r in group)
                for probe in ("original", "zero", "fixed", "padded")] == counts
    fit = DATA["fits"]
    assert sum(r["joint"] > fit[k.replace("pair", "ce")][s]["joint"]
               for k,g in fit.items() if k.endswith("pair") for s,r in g.items()) == 17
    for curve in DATA["demonstration_curves"].values():
        assert calc_area(curve["accuracy"]) == pytest.approx(curve["area"])
    assert mean(r["joint"] for r in fit["A-old-S1-ce"].values()) == pytest.approx(.3425)
