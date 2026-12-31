"""Read-only DIA-64–68 lineage audit. No import of code from the notebook or ZIP."""

import argparse
import ast
import base64
from collections import Counter
import hashlib
import io
import json
import lzma
from pathlib import Path
import zipfile
from unittest.mock import patch

import numpy as np
import torch

from experiments.nova.model import Nova
from tools.nova_gpu import ARMS, SEEDS, Bridge, digest, model_for
from tools.nova_session import identity, write
from tools.verify_nova import check

SOURCE = "6825e1902326870e725bbba69ab5f626a963aaaf59926275614faa956d9c9a2a"
INDEPENDENT = {"scratch50", "compact", "parent20"}


def read(z, name):
    return json.loads(z.read(name))


def sha(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(z):
    inv = read(z, "INVENTORY.json")
    check(
        len(z.namelist()) == len(inv) + 1
        and set(z.namelist()) == set(inv) | {"INVENTORY.json"},
        "roster",
    )
    for k, want in inv.items():
        with z.open(k) as f:
            check(sha(f) == want, k)
    return inv


def sources():
    book = json.loads(
        Path("notebooks/BALAH_JANUS_NOVA_LITE.ipynb").read_text(encoding="utf8")
    )
    chunks = []
    for cell in book["cells"]:
        s = "".join(cell["source"])
        if s.startswith("chunks.append("):
            chunks.append(ast.literal_eval(ast.parse(s).body[0].value.args[0]))
    blob = base64.b85decode("".join(chunks))
    check(hashlib.sha256(blob).hexdigest() == SOURCE, "notebook")
    data = json.loads(lzma.decompress(blob))
    for key in [
        "tools/nova_gpu.py",
        "tools/nova_session.py",
        "tools/nova_panels.py",
        "tools/train_nova.py",
        "tools/study_nova.py",
        "tools/verify_nova.py",
        "tools/admit_nova.py",
        "tools/audit_nova.py",
        "experiments/nova/model.py",
        "experiments/nova/engine.py",
        "experiments/nova/agent.py",
    ]:
        tree = ast.parse(Path(key).read_text(encoding="utf8"))
        for node in ast.walk(tree):
            if (
                isinstance(
                    node,
                    (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                )
                and ast.get_docstring(node) is not None
            ):
                node.body = node.body[1:] or [ast.Pass()]
        check(ast.dump(tree) == ast.dump(ast.parse(data[key])), key)
    return data


def load(z, seed, arm):
    base = f"seed-{seed}/{arm}/"
    f = read(z, base + "fit.json")
    with z.open(base + "weights.pt") as fp:
        obj = torch.load(io.BytesIO(fp.read()), map_location="cpu", weights_only=True)
    check(
        list(obj["config"]) == f["tag"]["config"] and obj["name"] == f["tag"]["name"],
        base,
    )
    m = Nova(*obj["config"])
    m.load_state_dict(obj["model"])
    check(
        digest(m) == obj["digest"] == f["digest"]
        and sum(p.numel() for p in m.parameters()) == f["params"],
        base,
    )
    return m.eval()


def exposure(f, n, arm):
    start = 0 if arm in INDEPENDENT else n
    end = n if arm == "parent20" else n * 2
    check(
        (f["tag"]["begin"], f["tag"]["end"], f["updates"], f["total_updates"])
        == (start, end, end - start, end),
        "lineage",
    )
    return end


def fused_uniform(t, a=0, b=1, **kwargs):
    """Reproduce Kaggle CPU Linear initialization on Windows (one FP32 rounding)."""
    check(
        a == -b
        and t.dtype == torch.float32
        and t.device.type == "cpu"
        and not kwargs.get("generator"),
        "unexpected init",
    )
    bound = float(np.float32(b))
    with torch.no_grad():
        return t.copy_(torch.rand_like(t).double() * (2 * bound) - bound)


def verify_fit(z, seed, arm, plan, inv, data, parent):
    base = f"seed-{seed}/{arm}/"
    f = read(z, base + "fit.json")
    t = f["tag"]
    n = plan["steps"]
    exposure(f, n, arm)
    check(
        t["name"] == f"nova-{seed}-{arm}"
        and t["seed"] == seed
        and t["plan"] == plan["id"]
        and t["torch"] == plan["torch"]
        and f["batch"] == plan["batch"],
        base,
    )
    parity = read(z, base + "parity.json")
    check(
        parity["step"] == t["begin"] + 2
        and len(bytes.fromhex(parity["matched"])) == 32
        and f["cold"],
        base,
    )
    check(read(z, base + "causal.json")["passed"], base)
    probe = {}
    for stage in ["stage0", "stage1"]:
        card = read(z, base + stage + "/GAUNTLET_GPU_SCORECARD.json")
        v = card["arms"][0]["verdicts"]
        check(
            card["counts"] == f[stage]
            and Counter(x["status"] for x in v) == Counter(f[stage])
            and not f[stage]["FAIL"]
            and not f[stage]["ADAPTER_ERROR"],
            base,
        )
        for x in v:
            if x["test_id"] in ("L03", "E01", "E02", "A02"):
                probe[x["test_id"]] = [x["value"], x["submetrics"]]
    check(probe["E01"][1]["parameter_count"] == f["params"], base)
    with zipfile.ZipFile(io.BytesIO(z.read(base + "handoff.zip"))) as h:
        man = read(h, "EVALUATION_HANDOFF_MANIFEST.json")
        with h.open("checkpoint.pt") as fp:
            check(
                sha(fp) == inv[base + "weights.pt"] == man["checkpoint_sha256"]
                and man["source_commit_sha"] == plan["commit"]
                and man["model_id"] == t["name"],
                base,
            )
        for k in ["experiments/nova/model.py", "tools/nova_gpu.py"]:
            check(h.read("model_snapshot/" + Path(k).name).decode() == data[k], k)
    with patch.object(torch.Tensor, "uniform_", fused_uniform):
        torch.manual_seed(seed)
        if arm in INDEPENDENT:
            init = model_for(None, arm, "cpu", False)
        else:
            # The GPU constructor first instantiates a fresh parent to load its tensors.
            Nova(parent.width, len(parent.blocks))
            init = parent.extend(
                15 if arm in ("grown50", "twin50") else 0,
                arm in ("grown50", "moments20"),
            )
    check(digest(init) == t["initial"], "initial " + base)
    del init
    m = load(z, seed, arm)
    curve = np.asarray(f.pop("curve"))
    check(
        np.isfinite(curve).all()
        and (np.diff(curve[:, 2]) > 0).all()
        and curve[:, 0].tolist() == list(range(t["begin"] + 256, t["end"] + 1, 256)),
        base,
    )
    y = curve[:, 1]
    return m, dict(
        f,
        parity=parity,
        probe=probe,
        parent=digest(parent) if arm not in INDEPENDENT else None,
        loss=dict(
            samples=len(y),
            minimum=y.min(),
            maximum=y.max(),
            first16=y[:16].mean(),
            last16=y[-16:].mean(),
            last16_sd=y[-16:].std(),
            series=y.round(6).tolist(),
        ),
    )


def run(z, out):
    data = sources()
    plan = read(z, "plan.json")
    check(
        plan["source"] == SOURCE
        and plan["id"] == identity({k: v for k, v in plan.items() if k != "id"})
        and plan["seeds"] == list(SEEDS)
        and not plan["smoke"],
        "plan",
    )
    inv = inventory(z)
    print("verified", len(inv), flush=True)
    status = read(z, "STATUS.json")
    jobs = read(z, "design.json")["jobs"]
    check(
        len(jobs) == 14 == status["finished_fits"] and not status["pending"],
        "completion",
    )
    check(
        read(z, "pilot/causal.json")["passed"]
        and read(z, "pilot/stage0/GAUNTLET_GPU_SCORECARD.json")["counts"]
        == plan["pilot"]["gate"],
        "pilot",
    )
    fits = {}
    for seed in SEEDS:
        parent = None
        for arm in ARMS:
            m, f = verify_fit(z, seed, arm, plan, inv, data, parent)
            check(
                [
                    j["updates"]
                    for j in jobs
                    if j["init_seed"] == seed and j["arm_id"] == arm
                ]
                == [f["updates"]],
                "design",
            )
            if arm == "parent20":
                parent = m
            fits[f["tag"]["name"]] = f
            del m
            print(seed, arm, "ok", flush=True)
    reports = read(z, "stage2/STAGE2_REPLAY_INPUTS.json")["arm_reports"]
    check(
        len(reports) == len(fits) and {r["model_id"] for r in reports} == set(fits),
        "stage2 roster",
    )
    groups = {"original": reports, "lifetime_mixed": [], "half": [], "full": []}
    for r in reports:
        f = fits[r["model_id"]]
        md = r["training_metadata"]
        seed = f["tag"]["seed"]
        arm = r["model_id"].split("-")[-1]
        check(
            md["attempted_updates"] == md["successful_updates"] == f["updates"]
            and md["effective_batch_size"] == f["batch"]
            and md["seed"] == seed
            and r["case_outcomes"]
            == read(z, f"seed-{seed}/primary/results.json")["outcomes"][arm],
            "replay",
        )
        total = f["total_updates"]
        item = dict(
            r,
            training_metadata=dict(
                md, attempted_updates=total, successful_updates=total
            ),
        )
        groups["lifetime_mixed"].append(item)
        groups["half" if arm == "parent20" else "full"].append(item)
    stages = {}
    for k, rows in groups.items():
        dest = out / k
        dest.mkdir(exist_ok=True, parents=True)
        stage = Bridge.run_v4_stage2_campaign(rows, out_dir=dest)
        write(dest / "stage2.json", stage)
        stages[k] = {
            field: stage[field] for field in ("counts", "coverage_summary", "warnings")
        }
        stages[k]["tests"] = {v["test_id"]: v["status"] for v in stage["verdicts"]}
    original = read(z, "stage2/stage2.json")
    check(
        stages["original"]["counts"]
        == original["counts"]
        == status["stage2"]
        == read(z, "stage2/GAUNTLET_GPU_SCORECARD.json")["counts"],
        "original",
    )
    write(
        out / "custody.json",
        dict(
            source=SOURCE,
            plan=plan,
            inventory=len(inv),
            clock=read(z, "clock.json"),
            fits=fits,
            stage2=stages,
            growth=status["growth"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with zipfile.ZipFile(args.archive) as z:
        run(z, args.out)
