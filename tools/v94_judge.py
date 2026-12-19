"""Post-hoc Gauntlet v4 audits. No optimizer step, no sealed cases."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

from experiments.v94 import data_budget as db
from gauntlet.v4.io_contract import LiveModelAdapter, compute_module_parameter_digest
from gauntlet.v4.runner import (
    run_single_tester,
    run_stage0_preflight,
    run_stage2_campaign,
)
from gauntlet.v4.scorecard import write_gpu_scorecard
from tools.v94_final import encode, logits


def dataset(m):
    train = []
    rows = []
    for i in range(4096):
        p, t = db.example(701, i)
        train.append({"prompt": p, "gold": t, "parent_id": p[3:]})
    for i in range(384):
        p, t = db.example(701, i, True)
        q = p[0] + f"{(int(p[1:3]) + 1) % 64:02d}" + p[3:]
        for prompt, gold, view in [
            (p, t, "base"),
            (
                q,
                db.solve(q),
                "relevant_edit" if db.solve(q) != t else "irrelevant_edit",
            ),
        ]:
            rows.append(
                {
                    "prompt": prompt,
                    "gold": gold,
                    "parent_id": p[3:],
                    "view": view,
                    "oracle_expected": db.solve(prompt),
                }
            )
    return {
        "train": train,
        "eval": rows,
        "rows": train + rows,
        "replication_records": [
            {"parameter_sha256": compute_module_parameter_digest(m), "seed": 701}
        ],
    }


class Core(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.core = m

    def forward(self, x):
        return logits(self.core, x)


def audit(m, original):
    torch.manual_seed(701)
    wrapper = Core(m).eval()
    mid = len(m.blocks) // 2

    @contextmanager
    def intervene(mode):
        def hook(module, args, out):
            if mode == "mute":
                return args[0]
            if mode != "sham":
                raise ValueError(mode)
            return out * (
                args[0].norm(dim=-1, keepdim=True)
                / out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            )

        h = m.blocks[mid].register_forward_hook(hook)
        try:
            yield
        finally:
            h.remove()

    def ablate(mode, cases, renderer):
        with intervene(mode):
            return original.predict_batch(cases, renderer)

    adapter = LiveModelAdapter(
        model_id=original.model_id,
        architecture_id="V94-S50",
        module=wrapper,
        device="cpu",
        io_contract=original.io_contract,
        score_choices_fn=original._score_choices_fn,
        ablate_fn=ablate,
        batch_size=8,
    )

    def gradient(mode):
        m.zero_grad(set_to_none=True)
        parts = 1 if mode == "full" else 2
        for i in range(parts):
            (db.loss(m, None, 701, i, 2 // parts) / parts).backward()
        g = torch.cat([p.grad.flatten() for p in m.parameters() if p.requires_grad])
        m.zero_grad(set_to_none=True)
        return g

    stage = run_stage0_preflight(adapter, dataset=dataset(m), train_step_fn=gradient)
    print(stage["counts"], flush=True)
    wrapper.eval()
    a03 = run_single_tester("A03", adapter=adapter).to_dict()

    @torch.inference_mode()
    def native():
        hits = {f: 0 for f in db.FAMILIES}
        for i in range(0, 96, 16):
            cases = [db.example(940019, k, True) for k in range(i, i + 16)]
            ids = torch.tensor([encode(p + t) for p, t in cases])
            ok = (wrapper(ids[:, :-1])[:, -12:].argmax(-1) == ids[:, -12:]).all(1)
            for (p, _), v in zip(cases, ok.tolist(), strict=True):
                hits[p[0]] += int(v)
        return hits

    results = {"clean": native()}
    for mode in ["mute", "sham"]:
        with intervene(mode):
            results[mode] = native()
    return {"stage0": stage, "A03": a03, "block": mid, "native": results}


def campaign(folder):
    arms = []
    stages = []
    metrics = json.loads(
        Path("Experiment Result/V9.4/BILLION_METRICS.json").read_bytes()
    )
    for key, meta in metrics["jobs"].items():
        arm = json.loads((folder / (key + "-gauntlet.json")).read_bytes())["stage1"]
        assert arm["model_id"] == key
        for v in arm["verdicts"]:
            assert v["status"] == meta["gauntlet"]["tests"][v["test_id"]]["status"]
        extra = json.loads((folder / (key + "-extend.json")).read_bytes())
        pre = extra["stage0"]
        if pre["model_id"] != key or extra["A03"]["test_id"] != "A03":
            raise ValueError("Stage mismatch")
        stages.append(pre)
        for i, v in enumerate(arm["verdicts"]):
            if v["test_id"] == "A03":
                arm["counts"][v["status"]] -= 1
                arm["verdicts"][i] = extra["A03"]
                arm["counts"][extra["A03"]["status"]] += 1
        updates = meta["exposure"]["microbatches"] // 2
        assert updates == 122071 and meta["exposure"]["target_tokens"] == updates * 8192
        arm["training_metadata"] = {
            "attempted_updates": updates,
            "successful_updates": updates,
            "effective_batch_size": 128,
            "n_seeds": 1,
        }
        arms.append(arm)
    rep = run_stage2_campaign(arms)
    write_gpu_scorecard(stages + arms + [rep], folder)
    (folder / "stage2.json").write_text(json.dumps(rep, indent=2))
    print(rep["counts"])


if __name__ == "__main__":
    campaign(Path(sys.argv[1]))
