"""Independent checks of active example choice, evidence custody and transfer."""

import json
from collections import Counter
from copy import deepcopy
from itertools import permutations
from math import log2

import pytest

from experiments.dia03.active import Forecast, observe
from experiments.dia03.active_audit import score
from experiments.dia03.active_campaign import compile_plan, execute, histories, replay
from experiments.dia03.active_report import paired
from experiments.dia03.active_study import (
    ARMS,
    STARTS,
    flip,
    independent_target,
    preflight_data,
    procedure,
    run,
    target,
    teach,
    world,
)
from experiments.dia03.adaptive_groups import AdaptiveGroups
from experiments.dia03.arena import mismatch
from experiments.dia03.transfer import suffix


def test_compiled_protocol():
    plan = compile_plan("a" * 40)
    assert plan["scope_audit"]["passed"] and len(plan["obligations"]) == 7
    assert len(plan["spec"]["seeds"]) == 320
    assert len(plan["jobs"]) == 64 * (5 * 9 + 2 * 8)
    assert all(j["updates"] == 3 and j["optimizer"] == "none" for j in plan["jobs"])
    assert not any(
        j["arm_id"] == "hit" and j["block_id"].endswith("demo") for j in plan["jobs"]
    )
    assert set(plan["spec"]["seeds"]).isdisjoint(
        compile_plan("a" * 40, True)["spec"]["seeds"]
    )


def test_worlds_and_audit_views():
    cases = {i: world(k, i) for i, k in enumerate(STARTS)}
    for c in cases.values():
        assert len({min(x, flip(x)) for x in c.words}) == 24
        assert all(set(x) == {"r", "s"} for x in c.words)
        assert all(
            c.answer(x) == independent_target(x, o) for x, o in zip(c.words, c.orders)
        )
    assert Counter(cases[0].orders[:4]).most_common(1)[0][1] == 2
    assert len(set(cases[2].orders)) == 1
    assert cases[3].orders[:4].count(cases[3].orders[-1]) == 1
    assert len(set(cases[4].orders)) > 2
    d = preflight_data(cases)
    assert {r["parent_id"] for r in d["train"]}.isdisjoint(
        r["parent_id"] for r in d["eval"]
    )
    for base, edited in zip(d["eval"][::2], d["eval"][1::2]):
        assert base["parent_id"] == edited["parent_id"] and base["gold"] == flip(
            edited["gold"]
        )


def test_group_score_by_exhaustive_orders():
    old, lesson, word = "rrrsss", "rssrrs", "rsrrss"
    ref = [p for p in permutations(range(6)) if target(old, p) == lesson]
    counts = Counter(target(word, p) for p in ref)
    assert len(counts) == 9 and len(set(counts.values())) == 1
    rank, scores = Forecast([[old, lesson]]).predict(word)
    assert set(rank[:9]) == set(counts)
    assert scores["hit"] == pytest.approx(6 / 9)
    assert scores["within"] == pytest.approx(log2(9) * 6 / 9)
    assert scores["entropy"] == pytest.approx(log2(9))
    assert scores["shape"] == pytest.approx(log2(20) * 6 / 20)
    _, demo = Forecast([[old, lesson]]).predict(word, demo=True)
    assert demo["within"] == pytest.approx(log2(9))


def test_uncertainty_about_identity_is_not_a_split():
    x = "rrrrssss"
    memory = Forecast([[x, x], [x, flip(x)]])
    _, scores = memory.predict(x)
    assert scores["entropy"] == pytest.approx(1)
    assert scores["within"] == 0 and scores["hit"] == 1


def test_positive_and_negative_queries():
    w = "ssssrrrr"
    qs = AdaptiveGroups().rank(w, "adaptive")[:6]
    no = dict.fromkeys(["", *qs], "0")
    assert observe([], w, no, "within") == []
    yes = {**no, qs[3]: "1"}
    assert observe([], w, yes, "within") == [[w, qs[3]]]
    assert observe([], w, yes, "frozen") == []
    with pytest.raises(ValueError):
        observe([], w, {**yes, qs[2]: "1"}, "within")
    with pytest.raises(ValueError):
        observe([], w, {w: "0"}, "random")


@pytest.mark.parametrize("mode", ARMS)
def test_paid_replay_after_every_round(mode):
    c = world("rare", 11)
    record = run(c, 11, mode)
    check = score(c, 11, mode, False, json.loads(json.dumps(record)))
    assert check["teacher_bits"] == 21 and check["guess_symbols"] == 144
    assert len(set(check["choices"])) == 3 and set(check["choices"]) <= set(c.pool)
    assert check["labels"] <= 128 and check["symbols"] <= 1024
    assert check["trajectory"][0]["stored"] == (0 if mode == "scratch" else 4)
    if mode == "frozen":
        assert len({s["state_sha256"] for s in record["purchases"]}) == 1
        assert all(p == record["predictions"][0] for p in record["predictions"])
    if mode == "random":
        assert check["choices"] == list(c.pool[:3])
        assert [len(p["scores"]) for p in record["purchases"]] == [12, 11, 10]


def test_holdout_never_visible_and_demo_does_not_buy_probes():
    c = world("recurring", 39)
    calls = []

    def buy(x, queries):
        assert x not in c.test and queries == []
        calls.append(x)
        return c.answer(x)

    purchases, snapshots = teach(c.prior, c.pool, buy, "within", True)
    assert len(calls) == len(set(calls)) == 3
    assert list(map(len, snapshots)) == [4, 5, 6, 7]
    assert purchases == run(c, 39, "within", True)["purchases"]


def test_cold_rescore_catches_tampering():
    c = world("rare", 71)
    original = run(c, 71, "within")
    for key, value in (
        ("reply", {}),
        ("state_sha256", "0" * 64),
        ("word", c.test[0]),
        ("scores", []),
    ):
        doc = deepcopy(original)
        doc["purchases"][0][key] = value
        with pytest.raises(ValueError):
            score(c, 71, "within", False, doc)
    doc = deepcopy(original)
    doc["predictions"][1][0].reverse()
    with pytest.raises(ValueError, match="reference prediction"):
        score(c, 71, "within", False, doc)
    doc = deepcopy(original)
    doc["procedure"]["replies"][0][1] = "1"
    with pytest.raises(ValueError, match="procedure reply"):
        score(c, 71, "within", False, doc)


def test_reachable_state_equivalence_after_restart():
    word = "rssrsrsr"
    result = procedure([word], word, 12)
    assert result["status"] == "exact"
    assert mismatch(result["machine"], suffix(word)) is None
    damaged = deepcopy(result["machine"])
    damaged["out"][0] = "1"
    assert mismatch(damaged, suffix(word)) == ""


def test_history_paired_interval():
    assert paired([1] * 4, draws=100)["interval_pp"] == [12.5, 12.5]
    result = paired([0, -3, 3, 0], draws=100)
    assert result["delta_pp"] == 0 and result["tie"] == 2
    assert result["interval_pp"][0] < 0 < result["interval_pp"][1]


def test_resume_and_missing_or_foreign_receipts(tmp_path):
    plan = compile_plan("a" * 40, True)
    block = plan["spec"]["blocks"][0]
    block["arms"] = ["within"]
    plan["spec"]["blocks"] = [block]
    plan["jobs"] = [
        j
        for j in plan["jobs"]
        if j["block_id"] == "recurring" and j["arm_id"] == "within"
    ]
    cases = histories(plan)
    execute(plan, cases, tmp_path)
    paths = sorted((tmp_path / "raw").glob("*.json"))
    before = paths[0].read_bytes()
    paths[1].unlink()
    with pytest.raises(ValueError, match="missing or extra shard"):
        replay(plan, cases, tmp_path)
    execute(plan, cases, tmp_path)
    assert paths[0].read_bytes() == before
    assert len(replay(plan, cases, tmp_path)["recurring"]) == 2
    doc = json.loads(before)
    doc["protocol"] = "wrong"
    paths[0].write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(ValueError, match="foreign shard"):
        replay(plan, cases, tmp_path)


def test_offline_viewer_matches_source_and_executes(tmp_path, monkeypatch):
    from tools.build_active_notebook import NOTEBOOK, build

    monkeypatch.chdir(tmp_path)
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf8"))
    assert notebook == build()
    env = {}
    for c in notebook["cells"]:
        if c["cell_type"] == "code":
            exec(compile("".join(c["source"]), c["id"], "exec"), env)  # noqa: S102
    assert not list(tmp_path.iterdir())
    result = env["result"]
    assert set(result["records"]) == set(ARMS)
    c = world(env["PANEL"], env["SEED"])
    for arm, record in result["records"].items():
        assert score(c, env["SEED"], arm, False, record) == result["scores"][arm]


def test_preflight_stops_on_corrupted_oracle(monkeypatch, tmp_path):
    from experiments.dia03 import active_campaign as campaign

    cases = {i: world("stable", i) for i in (1, 2)}
    bad = preflight_data(cases)
    bad["train"][0]["gold"] = flip(bad["train"][0]["gold"])
    monkeypatch.setattr(campaign, "preflight_data", lambda _: bad)
    with pytest.raises(ValueError, match="Stage 0"):
        campaign.preflight(cases, tmp_path)
    assert not (tmp_path / "raw").exists()
    report = json.loads((tmp_path / "stage0.json").read_text(encoding="utf8"))
    assert report["counts"]["FAIL"] == 1 and not report["preflight_passed"]


def test_smoke_end_to_end_resume_and_archive_custody(tmp_path, monkeypatch):
    from anra_v5.planthir.archives import verify_session_archive
    from experiments.dia03 import active_campaign as campaign
    from tools.verify_dia12 import check_bundle, from_zip

    # Interrupt the first attempt after one complete history.
    run_arm = campaign.run

    def stop_on_second(case, seed, *args):
        if seed == 102:
            raise InterruptedError("deliberate interruption")
        return run_arm(case, seed, *args)

    monkeypatch.setattr(campaign, "run", stop_on_second)
    with pytest.raises(InterruptedError):
        campaign.campaign(tmp_path, smoke=True)
    raw = tmp_path / "receipts" / "raw"
    assert [p.name for p in raw.iterdir()] == ["recurring-101.json"]
    first = (raw / "recurring-101.json").read_bytes()
    assert not (tmp_path / "exports" / "VERIFIED.json").exists()
    monkeypatch.setattr(campaign, "run", run_arm)
    report = campaign.campaign(tmp_path, smoke=True)
    assert report["jobs_replayed"] == 122 and not report["scientifically_complete"]
    assert first == (raw / "recurring-101.json").read_bytes()
    with pytest.raises(ValueError, match="verified results exist"):
        campaign.campaign(tmp_path, smoke=True)
    folder = tmp_path / "exports"
    assert campaign.campaign(tmp_path, smoke=True, replay_only=True) == report
    assert from_zip(check_bundle(folder, smoke=True), smoke=True) == report
    delivery = folder / "DELIVERY_RECEIPT.json"
    original = delivery.read_bytes()
    for field, key, value, error in (
        ("final_status", "source_commit", "0" * 40, "delivery receipt"),
        ("archive_sha256", "full", "0" * 64, "delivery receipt"),
        ("archives", "analysis", "other.zip", "delivery filename"),
        ("summary_entries", 0, "unknown.json", "inventory mismatch"),
    ):
        changed = json.loads(original)
        changed[field][key] = value
        delivery.write_text(json.dumps(changed), encoding="utf8")
        with pytest.raises(ValueError, match=error):
            check_bundle(folder, smoke=True)
    delivery.write_bytes(original)
    summary = folder / "BALAH_DIA12_SMOKE_SUMMARY.zip"
    receipt = verify_session_archive(
        summary,
        expected_source_commit=report["source"],
        required_members=["stage2.json", "GAUNTLET_GPU_SCORECARD.md"],
    )
    assert receipt["verified"]
    with pytest.raises(ValueError, match="SOURCE_COMMIT_MISMATCH"):
        verify_session_archive(summary, expected_source_commit="a" * 40)
    summary.write_bytes(summary.read_bytes()[:-5])
    with pytest.raises(ValueError):
        verify_session_archive(summary)
    with pytest.raises(ValueError):
        check_bundle(folder, smoke=True)


def test_offline_intervention_leaves_behavior_and_receipts_unchanged():
    from tools.dia12_diagnosis import intervene

    case = world("rare", 4340)
    record = run(case, 4340, "within")
    evidence = score(case, 4340, "within", False, record)
    snapshot = deepcopy(evidence)
    result = intervene(case, evidence)
    assert evidence == snapshot
    assert evidence["positives"] == [0, 0, 0]
    assert result["observed"] == 0 and result["reveal_misses"] == 4
    assert result["filter_prior"] == 0 and result["both"] == 5
    with pytest.raises(ValueError, match="stable return"):
        intervene(world("independent", 4401), evidence)
    evidence["trajectory"][-1]["top1"] = 2
    with pytest.raises(ValueError, match="factual mismatch"):
        intervene(case, evidence)
