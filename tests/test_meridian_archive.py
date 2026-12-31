import io
import json
from zipfile import ZipFile
import hashlib

import pytest

from tools.audit_meridian import PANELS, RATES, robustness, verify_handoffs


def test_paired_gate_and_stage_drift():
    results = {}
    expected = {}
    for width in ("512", "0"):
        rows = []
        for seed in (401, 409, 419):
            gain = 0 if width == "0" and seed == 419 else 3
            rows.append({"seed": seed, "0": 0, "15": 0, "30": gain})
            for course in ("clean", "corrupt"):
                table = {
                    p: {
                        r: {
                            "n": 1024,
                            "correct": 10
                            + int(course == "corrupt" and r == "30" and gain > 0),
                        }
                        for r in RATES
                    }
                    for p in PANELS
                }
                results[f"robust-{width}-{seed}-{course}"] = {
                    "metrics": {"robustness": table}
                }
        expected[width] = {"extra_correct_of_3072": rows, "pass": width == "512"}
    summary = robustness(results, {"DIA32": expected})
    assert summary["512"]["passed"] and not summary["0"]["passed"]
    expected["0"]["pass"] = True
    with pytest.raises(ValueError, match="decision drift"):
        robustness(results, {"DIA32": expected})


def test_handoff_digest(tmp_path):
    weights = b"test bytes"
    for altered in (False, True):
        buf = io.BytesIO()
        with ZipFile(buf, "w") as hand:
            hand.writestr("checkpoint.pt", weights + (b"x" if altered else b""))
            hand.writestr(
                "EVALUATION_HANDOFF_MANIFEST.json",
                json.dumps(
                    dict(
                        model_id="foo",
                        source_commit_sha="base",
                        checkpoint_file="checkpoint.pt",
                        checkpoint_sha256=hashlib.sha256(weights).hexdigest(),
                    )
                ),
            )
        with ZipFile(tmp_path / "outer.zip", "w") as z:
            z.writestr("foo/handoff.zip", buf.getvalue())
        with ZipFile(tmp_path / "outer.zip") as z:
            if altered:
                with pytest.raises(ValueError, match="foo hash"):
                    verify_handoffs(z, [dict(name="foo")], "base")
            else:
                assert len(verify_handoffs(z, [dict(name="foo")], "base")) == 1
