"""Synthetic custody fixtures exercise the entire registry without a training campaign."""
from hashlib import sha256
from zipfile import ZipFile

import pytest
from anra_v5.palantiri import write_json_safe
from anra_v5.planthir.archives import write_typed_checkpoint_manifest
from gauntlet.contracts import canonical_sha256

from experiments.v9.delivery import bind, export, restore, NOMINEES
from experiments.v9.evaluation import panel, challenges, replay
from experiments.v9.plan import PARTS, LEGACY, scope
from experiments.v9.train import identity, load
from experiments.v9.rescore import verify

SOURCE = "7"*40


def fixture(root, j):
    spec = identity(j, SOURCE, True)
    slot = root/"jobs"/j.id/"slot0"
    slot.mkdir(parents=True)
    blob = j.id.encode()
    digest = sha256(blob).hexdigest()
    (slot/"state.pt").write_bytes(blob)
    write_typed_checkpoint_manifest(slot, checkpoint_type="exact_resume", model_sha256=digest,
        global_update=2, optimizer_included=True, scaler_included=True, rng_included=True,
        cursor_included=True, metadata={"spec": spec})
    items = panel("validation", j.stage=="B", True)
    evidence = dict(task=canonical_sha256(items), actions=["QUERY"]*8, composition=[[], []])
    if j.mode in LEGACY:
        evidence["controller"] = [{"prediction":"ABSTAIN"}]*8
    if j.stage == "B":
        grids, demos = challenges(True)
        evidence.update(random=["QUERY"]*8, cents=["QUERY"]*8, grid=[["QUERY"]*len(g) for g in grids], demo=["ABSTAIN"]*len(demos))
    rec = dict(spec=spec, history=[dict(update=n, stream="fixture") for n in (1, 2)], profile=False,
               parameters=1, peak_bytes=1, p90=.1, elapsed=.2, checkpoint=digest,
               metrics=replay(j, evidence, True), evidence=evidence)
    if j.nominee:
        (root/"nominees").mkdir(exist_ok=True)
        (root/"nominees"/f"{j.id}.pt").write_bytes(blob)
        rec["nominee"] = digest
    rec["digest"] = canonical_sha256(rec)
    write_json_safe(root/"receipts"/f"{j.id}.json", rec)


def test_four_shards_110_receipts_recovery_and_confirmation(tmp_path):
    archive = None
    for i, name in enumerate(PARTS):
        root, dest = tmp_path/name, tmp_path/("exports"+name)
        if archive:
            restore(archive, root, name, SOURCE, tiny=True)
        lock = bind(root, SOURCE, True)
        for j in scope(name):
            fixture(root, j)
        if name == "B2":
            pending = export(root, dest, name, SOURCE, tiny=True)
            assert pending["status"] == "PARTIAL" and not pending["study_complete"]
            assert not lock.inspect(pending["completed"])["unlocked"]
            items = panel("confirm", False, True)
            for j in NOMINEES:
                evidence = dict(task=canonical_sha256(items), actions=["QUERY"]*8)
                write_json_safe(root/"confirmation"/f"{j.id}.json", dict(
                    weights=sha256(j.id.encode()).hexdigest(), evidence=evidence,
                    metrics=replay(j, evidence, True, "confirm")))
        result = export(root, dest, name, SOURCE, tiny=True)
        assert result["status"] == "COMPLETE" and result["delivery_verified"]
        assert len(result["completed"]) == (35,70,90,110)[i]
        assert result["obligations"]["scientifically_complete"] == (name=="B2")
        archive = dest/f"ELENDRIL_V9{name}_FULL.zip"
        with ZipFile(archive) as z:
            assert sum(n.endswith("/state.pt") for n in z.namelist()) == len(scope(name))
    effects = load(root/"COMPARISONS.json")["effects"]
    assert len(effects) == 37
    assert {e["factor"] for e in effects} == {"readout", "schedule", "paired_loss"}
    assert not result["study_complete"]
    assert not load(root/"PRIMARY.json")["eligible_for_review"]
    with pytest.raises(ValueError):
        verify(archive, SOURCE, tiny=False)


def test_one_clock_resume_mid_stage_and_confirmation(tmp_path, monkeypatch):
    from experiments.v9.combined import sequence, FULL
    from experiments.v9.worker import weight_path, compact
    from experiments.v9.delivery import inspect
    monkeypatch.delenv("PLANTHIR_RESUME_INPUT", raising=False)
    calls, trained = [], set()
    deadline = float("inf")

    def stage(name, source, root, dest, inputs, end, *, combined):
        assert combined and end == deadline
        calls.append(name)
        bind(root, source, True)
        records, slots = inspect(root, name, source, True, combined=True)
        for j in scope(name):
            if j.id in records:
                continue
            assert j.id not in trained
            fixture(root, j)
            path = weight_path(root, j)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(j.id.encode())
            file = root/"receipts"/f"{j.id}.json"
            rec = load(file)
            rec.pop("digest")
            rec["weights"] = rec["checkpoint"]
            rec["digest"] = canonical_sha256(rec)
            write_json_safe(file, rec)
            compact(root, j, rec, source, True)
            trained.add(j.id)
            if name == "A2" and len(trained) == 44:
                break
        if name == "B2" and calls.count(name) == 2:
            items = panel("confirm", False, True)
            for j in NOMINEES:
                evidence = dict(task=canonical_sha256(items), actions=["QUERY"]*8)
                write_json_safe(root/"confirmation"/f"{j.id}.json", dict(
                    weights=sha256(j.id.encode()).hexdigest(), evidence=evidence,
                    metrics=replay(j, evidence, True, "confirm")))
        return export(root, dest, name, source, tiny=True, combined=True)

    inputs = tmp_path/"empty"
    for n, count in enumerate((44, 110, 110)):
        dest = tmp_path/f"output{n}"
        result = sequence(SOURCE, tmp_path/f"work{n}", dest, inputs, deadline, stage, tiny=True)
        assert result["status"] == ("COMPLETE" if n == 2 else "PARTIAL")
        assert len(result["completed"]) == count and len(result["pending"]) == 110-count
        assert len(result["pending_confirmation"]) == (0 if n == 2 else 10)
        assert not result["study_complete"]  # Synthetic fixtures never qualify.
        with ZipFile(dest/FULL) as z:
            assert len([p for p in z.namelist() if p.endswith(".pt")]) == count
        assert verify(dest/"ELENDRIL_V9_ANALYSIS.zip", SOURCE, True)["responses_rescored"] == count
        inputs = dest
    assert calls == ["A1", "A2", "A2", "B1", "B2", "B2"]
