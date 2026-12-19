import hashlib
import json
import runpy
from pathlib import Path

import pytest

from experiments.v94 import notebook, plan
from gauntlet.contracts import canonical_sha256

PIN = "df5efe94e58f42f071e3af1711cb654f0f635143"


@pytest.mark.parametrize("volume", plan.VOLUMES)
def test_release(monkeypatch, tmp_path, volume):
    from dataclasses import asdict

    jobs = tuple(plan.jobs(volume))
    protocol = canonical_sha256(
        {
            "version": "94a",
            "volume": volume,
            "jobs": [asdict(j) for j in jobs],
            "parents": plan.parents.HASHES,
            "batch": plan.BATCH,
            "micro": 2,
        }
    )
    for attr, value in (("VOLUME", volume), ("JOBS", jobs), ("PROTOCOL", protocol)):
        monkeypatch.setattr(notebook, attr, value)
    prefix = "ELENDRIL_V94_" + volume.upper()
    path = Path("notebooks") / (prefix + "_KAGGLE_T4X2.ipynb")
    expected = notebook.serialize_pinned_notebook(notebook.build(PIN))
    assert path.read_bytes().replace(b"\r\n", b"\n") == expected
    cells = json.loads(expected)["cells"]
    code = "".join(cells[-1]["source"])
    cell = tmp_path / "delivery_cell.py"
    cell.write_text(code, encoding="utf8")
    scope = {
        "Path": Path,
        "SOURCE_SHA": PIN,
        "OWNER_AUTHORIZED": True,
        "OUTPUT_ROOT": str(tmp_path),
    }
    keys = [j.id for j in jobs]
    receipt = {
        "source": PIN,
        "protocol": protocol,
        "delivery_verified": True,
        "status": "PARTIAL",
        "registry": keys,
        "completed": keys[:-1],
        "pending": keys[-1:],
        "failures": [],
        "zip_sha256": {},
    }
    for kind in ["analysis", "full"]:
        item = tmp_path / f"{prefix}_{kind.upper()}.zip"
        item.write_bytes(kind.encode())
        receipt["zip_sha256"][kind] = hashlib.sha256(item.read_bytes()).hexdigest()
    status = tmp_path / "FINAL_STATUS.json"
    status.write_text(json.dumps(receipt))
    runpy.run_path(str(cell), init_globals=scope)
    receipt["status"] = "COMPLETE"
    status.write_text(json.dumps(receipt))
    with pytest.raises(RuntimeError, match="completion"):
        runpy.run_path(str(cell), init_globals=scope)
    receipt.update(completed=keys, pending=[])
    status.write_text(json.dumps(receipt))
    runpy.run_path(str(cell), init_globals=scope)
    item.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="ZIP"):
        runpy.run_path(str(cell), init_globals=scope)
